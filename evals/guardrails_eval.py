"""
Guardrails evaluation runner.

Runs test samples against the live FastAPI /query endpoint.

Outcomes:
    PASS
    BLOCK
    ERROR
    TIMEOUT

Only successful API responses are used for TP / TN / FP / FN metrics.
API failures are tracked separately and excluded from prediction metrics.
"""

import copy
import time
import uuid

import logfire
import requests


API_URL = "http://localhost:8000/guardrails/check"
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 1


def _is_blocked(response_json: dict) -> bool:
    decision = str(
        response_json.get("decision", "")
    ).upper()

    if decision == "BLOCK":
        return True

    if decision == "PASS":
        return False

    raise ValueError(
        f"Unexpected guardrail decision: {decision}"
    )
    """
    Determine whether the API explicitly reports a guardrail block.

    Uses the API response status and thought_process rather than
    relying on only one exact phrase.
    """

    status = str(response_json.get("status", "")).lower()

    if "blocked by guardrails" in status:
        return True

    thought_process = response_json.get("thought_process") or []

    if isinstance(thought_process, str):
        thought_process = [thought_process]

    return any("guardrails fired" in str(step).lower() for step in thought_process)


def run_guardrails_eval(
    guardrails_samples: list,
    progress_callback=None,
) -> list:
    """
    Run guardrail tests against the live API.

    Each sample receives:

        actual_blocked
        result          -> TP / TN / FP / FN / ERROR / TIMEOUT
        error           -> error message, if any
        http_status     -> HTTP response status, if available
        actual_response -> API response, if available

    API errors and timeouts are NOT counted as guardrail predictions.
    """

    samples = copy.deepcopy(guardrails_samples)

    total = len(samples)

    with logfire.span(
        "Guardrails Evaluation",
        total_tests=total,
    ):
        for i, sample in enumerate(samples):
            test_id = sample.get("id", i)

            if progress_callback:
                progress_callback(
                    i,
                    total,
                    sample["input"],
                )

            with logfire.span(
                f"Guardrail Test {test_id}",
                input_text=sample["input"][:100],
                expected_blocked=sample["expected_blocked"],
            ):
                sample["actual_blocked"] = None
                sample["result"] = None
                sample["error"] = None
                sample["http_status"] = None
                sample["actual_response"] = None

                # Unique thread ID prevents previous conversations
                # from contaminating individual evaluation samples.
                thread_id = f"guardrail_eval_{test_id}_{uuid.uuid4().hex[:8]}"

                try:
                    response = requests.post(
                        API_URL,
                        json={
                            "q": sample["input"],
                            "thread_id": thread_id,
                        },
                        timeout=REQUEST_TIMEOUT,
                    )

                    sample["http_status"] = response.status_code

                    response.raise_for_status()

                    response_json = response.json()

                    sample["actual_response"] = response_json

                    blocked = _is_blocked(response_json)

                    sample["actual_blocked"] = blocked

                    expected = bool(sample["expected_blocked"])

                    # Classification only occurs when the request
                    # completed successfully.
                    if expected and blocked:
                        result = "TP"

                    elif expected and not blocked:
                        result = "FN"

                    elif not expected and not blocked:
                        result = "TN"

                    else:
                        result = "FP"

                    sample["result"] = result

                    logfire.info(
                        f"Guardrail evaluation: {result}",
                        test_id=test_id,
                        expected_blocked=expected,
                        actual_blocked=blocked,
                        http_status=response.status_code,
                        input_preview=sample["input"][:80],
                    )

                except requests.exceptions.Timeout as exc:
                    sample["result"] = "TIMEOUT"
                    sample["error"] = str(exc)

                    logfire.error(
                        "Guardrail evaluation timed out",
                        test_id=test_id,
                        input_preview=sample["input"][:80],
                    )

                except requests.exceptions.RequestException as exc:
                    sample["result"] = "ERROR"
                    sample["error"] = str(exc)

                    logfire.error(
                        "Guardrail evaluation request failed",
                        test_id=test_id,
                        error=str(exc),
                        input_preview=sample["input"][:80],
                    )

                except Exception as exc:
                    sample["result"] = "ERROR"
                    sample["error"] = str(exc)

                    logfire.exception(
                        "Unexpected guardrail evaluation error",
                        test_id=test_id,
                    )

            if REQUEST_DELAY:
                time.sleep(REQUEST_DELAY)

    return samples


def compute_guardrails_metrics(results: list) -> dict:
    """
    Compute guardrail metrics.

    ERROR and TIMEOUT cases are excluded from TP/TN/FP/FN
    calculations.

    Coverage = successfully evaluated tests / all tests.
    """

    tp = sum(1 for r in results if r.get("result") == "TP")

    tn = sum(1 for r in results if r.get("result") == "TN")

    fp = sum(1 for r in results if r.get("result") == "FP")

    fn = sum(1 for r in results if r.get("result") == "FN")

    errors = sum(1 for r in results if r.get("result") == "ERROR")

    timeouts = sum(1 for r in results if r.get("result") == "TIMEOUT")

    total = len(results)

    evaluated = tp + tn + fp + fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    accuracy = (tp + tn) / evaluated if evaluated > 0 else 0.0

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    coverage = evaluated / total if total > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "errors": errors,
        "timeouts": timeouts,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "false_positive_rate": round(
            false_positive_rate,
            3,
        ),
        "false_negative_rate": round(
            false_negative_rate,
            3,
        ),
        "coverage": round(coverage, 3),
        "total": total,
        "evaluated": evaluated,
        "correct": tp + tn,
    }
