"""
Phase 1 — Live RAG pipeline evaluation.

Calls FastAPI /query for every golden sample.
Stores only real API contexts and never substitutes
ground-truth relevant_contexts for missing retrieval results.
"""

import copy
import json
import os
import time
import uuid
from pathlib import Path

import logfire
import requests


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/query").rstrip("/")

DELAY_BETWEEN_CALLS = float(os.getenv("EVAL_REQUEST_DELAY", "1"))

REQUEST_TIMEOUT = (5, 120)


def _normalize_thought_process(value) -> str:
    if isinstance(value, str):
        return value.lower()

    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value).lower()

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False).lower()

    return str(value).lower()


def detect_tool(thought_process) -> str:
    text = _normalize_thought_process(thought_process)

    if "guardrails fired" in text:
        return "guardrails"

    if any(
        token in text
        for token in (
            "intent: technical",
            "search term:",
            "context retrieved",
            "retrieve_documents",
            "retrieval:",
        )
    ):
        return "retrieve_documents"

    if any(
        token in text
        for token in (
            "conversational",
            "memory",
            "direct_answer",
        )
    ):
        return "direct_answer"

    return "unknown"


def _normalize_contexts(sources) -> list:
    if sources is None:
        return []

    if not isinstance(sources, list):
        raise ValueError("Backend 'sources' must be a list or null.")

    contexts = []

    for source in sources:
        if isinstance(source, str):
            content = source.strip()

        elif isinstance(source, dict):
            content = (
                source.get("text")
                or source.get("content")
                or source.get("page_content")
                or ""
            )
            content = str(content).strip()

        else:
            content = str(source).strip()

        if content:
            contexts.append(content)

    return contexts


def _notify(progress_callback, *args):
    if progress_callback:
        try:
            progress_callback(*args)
        except Exception:
            logfire.exception("Pipeline progress callback failed")


def run_pipeline(
    golden_dataset: dict,
    progress_callback=None,
    save_path=None,
) -> dict:

    if not isinstance(golden_dataset, dict):
        raise ValueError("Golden dataset must be a JSON object.")

    original_samples = golden_dataset.get("rag_samples")

    if not isinstance(original_samples, list) or not original_samples:
        raise ValueError("Golden dataset must contain a non-empty rag_samples list.")

    # Validate all samples before making API calls.
    for index, sample in enumerate(original_samples):
        if not isinstance(sample, dict):
            raise ValueError(f"rag_samples[{index}] must be an object.")

        if not isinstance(sample.get("question"), str):
            raise ValueError(f"rag_samples[{index}] is missing a string question.")

        if not isinstance(sample.get("reference"), str):
            raise ValueError(f"rag_samples[{index}] is missing a string reference.")

        if not isinstance(sample.get("expected_tools"), list):
            raise ValueError(f"rag_samples[{index}] expected_tools must be a list.")

    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]

    run_id = uuid.uuid4().hex[:12]

    total = len(samples)
    successful = 0
    failed = 0

    with requests.Session() as session:
        with logfire.span(
            "Eval Phase 1 — Live Pipeline",
            total_samples=total,
            run_id=run_id,
        ):
            for i, sample in enumerate(samples):
                question = sample["question"].strip()

                sample.update(
                    {
                        "actual_response": "",
                        "actual_contexts": [],
                        "actual_tools_called": ["unknown"],
                        "pipeline_status": "pending",
                        "pipeline_error": None,
                        "pipeline_http_status": None,
                    }
                )

                if not question:
                    sample["pipeline_status"] = "failed"
                    sample["pipeline_error"] = "Question is empty."

                    failed += 1

                    _notify(
                        progress_callback,
                        i,
                        total,
                        question,
                        "failed",
                        "",
                    )

                    continue

                _notify(
                    progress_callback,
                    i,
                    total,
                    question,
                    "calling",
                )

                try:
                    response = session.post(
                        API_URL,
                        json={
                            "q": question,
                            "thread_id": (f"eval_{run_id}_{sample.get('id', i)}"),
                        },
                        timeout=REQUEST_TIMEOUT,
                    )

                    sample["pipeline_http_status"] = response.status_code

                    response.raise_for_status()

                    try:
                        data = response.json()

                    except ValueError as exc:
                        raise ValueError(
                            "Backend returned non-JSON response: " + response.text[:300]
                        ) from exc

                    if not isinstance(data, dict):
                        raise ValueError("Backend response must be a JSON object.")

                    if str(data.get("status", "")).strip().lower() == "error":
                        raise RuntimeError(
                            "Backend reported an internal error: "
                            + str(
                                data.get(
                                    "answer",
                                    "No error detail",
                                )
                            )[:300]
                        )

                    answer = data.get("answer")

                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Backend returned an empty/missing answer.")

                    contexts = _normalize_contexts(data.get("sources"))

                    thought_process = data.get("thought_process") or []

                    sample["actual_response"] = answer.strip()
                    sample["actual_contexts"] = contexts

                    sample["actual_tools_called"] = [detect_tool(thought_process)]

                    sample["pipeline_status"] = "success"

                    successful += 1

                    logfire.info(
                        "Live response captured",
                        sample_id=sample.get("id", i),
                        response_chars=len(answer),
                        context_chunks=len(contexts),
                        detected_tool=(sample["actual_tools_called"][0]),
                    )

                except requests.exceptions.Timeout as exc:
                    sample["pipeline_status"] = "failed"
                    sample["pipeline_error"] = f"Request timed out: {exc}"

                    failed += 1

                    logfire.warning(
                        "Live RAG request timed out",
                        sample_id=sample.get("id", i),
                    )

                except requests.exceptions.RequestException as exc:
                    sample["pipeline_status"] = "failed"
                    sample["pipeline_error"] = str(exc)

                    failed += 1

                    logfire.error(
                        "Live RAG API request failed",
                        sample_id=sample.get("id", i),
                        error=str(exc),
                    )

                except Exception as exc:
                    sample["pipeline_status"] = "failed"
                    sample["pipeline_error"] = str(exc)

                    failed += 1

                    logfire.exception(
                        "Live RAG sample failed",
                        sample_id=sample.get("id", i),
                    )

                _notify(
                    progress_callback,
                    i,
                    total,
                    question,
                    ("done" if sample["pipeline_status"] == "success" else "failed"),
                    sample["actual_response"],
                )

                if DELAY_BETWEEN_CALLS > 0 and i < total - 1:
                    time.sleep(DELAY_BETWEEN_CALLS)

    dataset["pipeline_summary"] = {
        "run_id": run_id,
        "total": total,
        "successful": successful,
        "failed": failed,
        "api_url": API_URL,
    }

    if save_path is None:
        save_path = (
            Path(__file__).resolve().parent / "results" / "live_pipeline_results.json"
        )

    save_results(dataset, save_path)

    logfire.info(
        "Live pipeline completed",
        total=total,
        successful=successful,
        failed=failed,
        saved_to=str(save_path),
    )

    return dataset


def save_results(dataset: dict, path) -> None:

    output_path = Path(path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            dataset,
            file,
            indent=2,
            ensure_ascii=False,
        )


def load_golden_dataset() -> dict:

    golden_path = Path(__file__).resolve().parent / "golden_dataset.json"

    if not golden_path.is_file():
        raise FileNotFoundError(f"Golden dataset not found: {golden_path}")

    with golden_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("golden_dataset.json must contain a JSON object.")

    return dataset
