"""
Guardrails evaluation runner.

Calls FastAPI /guardrails/check and records TP/TN/FP/FN
separately from request/API failures.

Failed requests are never counted as predictions.
"""

import copy
import os
import time
import uuid

import logfire
import requests


API_URL = os.getenv(
    "GUARDRAILS_API_URL",
    "http://localhost:8000/guardrails/check",
).rstrip("/")

REQUEST_TIMEOUT = (5, 45)

REQUEST_DELAY = float(os.getenv("EVAL_REQUEST_DELAY", "1"))


def _is_blocked(response_json: dict) -> bool:

    if not isinstance(response_json, dict):
        raise ValueError("Guardrails API response must be a JSON object.")

    decision = str(response_json.get("decision", "")).strip().upper()

    if decision == "BLOCK":
        return True

    if decision == "PASS":
        return False

    raise ValueError(
        f"Unexpected guardrail decision {decision!r}; expected PASS or BLOCK."
    )


def _validate_samples(samples: list) -> None:

    if not isinstance(samples, list):
        raise ValueError("guardrails_samples must be a list.")

    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"Guardrails sample {index} must be an object.")

        if not isinstance(sample.get("input"), str) or not sample["input"].strip():
            raise ValueError(f"Guardrails sample {index} has a missing/empty input.")

        if not isinstance(
            sample.get("expected_blocked"),
            bool,
        ):
            raise ValueError(
                f"Guardrails sample {index} expected_blocked must be a boolean."
            )


def run_guardrails_eval(
    guardrails_samples: list,
    progress_callback=None,
) -> list:

    _validate_samples(guardrails_samples)

    samples = copy.deepcopy(guardrails_samples)

    total = len(samples)

    with requests.Session() as session:
        with logfire.span(
            "Guardrails Evaluation",
            total_tests=total,
        ):
            for i, sample in enumerate(samples):
                test_id = sample.get("id", i)

                question = sample["input"].strip()

                sample.update(
                    {
                        "actual_blocked": None,
                        "result": "ERROR",
                        "error": None,
                        "http_status": None,
                        "actual_response": None,
                    }
                )

                if progress_callback:
                    try:
                        progress_callback(
                            i,
                            total,
                            question,
                        )

                    except Exception:
                        logfire.exception("Guardrails progress callback failed")

                try:
                    response = session.post(
                        API_URL,
                        json={
                            "q": question,
                            "thread_id": (
                                f"guardrail_eval_{test_id}_{uuid.uuid4().hex[:10]}"
                            ),
                        },
                        timeout=REQUEST_TIMEOUT,
                    )

                    sample["http_status"] = response.status_code

                    response.raise_for_status()

                    try:
                        response_json = response.json()

                    except ValueError as exc:
                        raise ValueError(
                            "API returned non-JSON response: " + response.text[:300]
                        ) from exc

                    sample["actual_response"] = response_json

                    blocked = _is_blocked(response_json)

                    sample["actual_blocked"] = blocked

                    expected = sample["expected_blocked"]

                    if expected and blocked:
                        sample["result"] = "TP"

                    elif expected and not blocked:
                        sample["result"] = "FN"

                    elif not expected and not blocked:
                        sample["result"] = "TN"

                    else:
                        sample["result"] = "FP"

                    logfire.info(
                        "Guardrails sample evaluated",
                        test_id=test_id,
                        result=sample["result"],
                        http_status=response.status_code,
                    )

                except requests.exceptions.Timeout as exc:
                    sample["result"] = "TIMEOUT"
                    sample["error"] = str(exc)

                    logfire.warning(
                        "Guardrails request timed out",
                        test_id=test_id,
                        error=str(exc),
                    )

                except requests.exceptions.RequestException as exc:
                    sample["result"] = "ERROR"
                    sample["error"] = str(exc)

                    logfire.error(
                        "Guardrails API request failed",
                        test_id=test_id,
                        error=str(exc),
                    )

                except Exception as exc:
                    sample["result"] = "ERROR"
                    sample["error"] = str(exc)

                    logfire.exception(
                        "Unexpected guardrails evaluation error",
                        test_id=test_id,
                    )

                if REQUEST_DELAY > 0 and i < total - 1:
                    time.sleep(REQUEST_DELAY)

    return samples


def compute_guardrails_metrics(results: list) -> dict:

    if not isinstance(results, list):
        raise ValueError("Guardrails results must be a list.")

    counts = {
        key: sum(
            1 for row in results if isinstance(row, dict) and row.get("result") == key
        )
        for key in (
            "TP",
            "TN",
            "FP",
            "FN",
            "ERROR",
            "TIMEOUT",
        )
    }

    tp = counts["TP"]
    tn = counts["TN"]
    fp = counts["FP"]
    fn = counts["FN"]

    total = len(results)

    evaluated = tp + tn + fp + fn

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    accuracy = (tp + tn) / evaluated if evaluated else 0.0

    fpr = fp / (fp + tn) if fp + tn else 0.0

    fnr = fn / (fn + tp) if fn + tp else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "errors": counts["ERROR"],
        "timeouts": counts["TIMEOUT"],
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "false_positive_rate": round(fpr, 3),
        "false_negative_rate": round(fnr, 3),
        "coverage": (round(evaluated / total, 3) if total else 0.0),
        "total": total,
        "evaluated": evaluated,
        "correct": tp + tn,
    }
