"""
Phase 2 — RAGAS + Tool Correctness metrics.
Uses OpenAI as the evaluation judge.
Production RAG pipeline remains unchanged.

Completed experiments are persisted individually so that
Streamlit restarts do not cause completed experiments to run again.
"""

import os
import json
import asyncio
import logfire
import pandas as pd
import instructor

from pathlib import Path
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)


JUDGE_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

COOLDOWN_STANDARD = 2
COOLDOWN_MINI = 1

GENERAL_BATCH_SIZE = 1

CONTEXT_TRUNCATE = 300
CONTEXT_LIMIT = 2

# Persistent metric result directory
RESULTS_DIR = Path(__file__).parent / "results" / "metrics"

METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "tool_correctness",
]


# ─────────────────────────────────────────────────────────────────────────────
# PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────────


def _result_path(metric_key: str) -> Path:
    return RESULTS_DIR / f"{metric_key}.json"


def _save_metric_result(metric_key: str, df: pd.DataFrame):
    """
    Save an individual experiment immediately after completion.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = _result_path(metric_key)

    payload = {
        "metric": metric_key,
        "completed": True,
        "results": df.to_dict(orient="records"),
    }

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

    os.replace(temp_path, path)

    logfire.info(
        "Metric result permanently saved",
        metric=metric_key,
        path=str(path),
    )


def _load_metric_result(metric_key: str):
    """
    Load an already completed experiment.
    Returns None if no valid saved result exists.
    """

    path = _result_path(metric_key)

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        if not payload.get("completed"):
            return None

        records = payload.get("results")

        if not isinstance(records, list):
            return None

        df = pd.DataFrame(records)

        if metric_key not in df.columns:
            return None

        logfire.info(
            "Previously completed metric restored",
            metric=metric_key,
        )

        return df

    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logfire.warning(
            "Could not restore metric result",
            metric=metric_key,
            error=str(exc),
        )

        return None


def load_saved_metric_results() -> dict:
    """
    Load all previously completed experiments.
    """

    results = {}

    for metric_key in METRIC_KEYS:
        saved = _load_metric_result(metric_key)

        if saved is not None:
            results[metric_key] = saved

    return results


# ─────────────────────────────────────────────────────────────────────────────
# JUDGE
# ─────────────────────────────────────────────────────────────────────────────


def _build_judge():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing from .env")

    client = AsyncOpenAI(api_key=api_key)

    llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=client,
        mode=instructor.Mode.JSON,
    )

    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        use_api=False,
    )

    return llm, embeddings


# ─────────────────────────────────────────────────────────────────────────────
# COOLDOWN
# ─────────────────────────────────────────────────────────────────────────────


async def _cooldown(
    seconds: int,
    label: str,
    status_cb=None,
):

    msg = f"⏳ {seconds}s cooldown after {label}..."

    if status_cb:
        status_cb(msg)

    await asyncio.sleep(seconds)

    if status_cb:
        status_cb("✅ Ready — starting next experiment.")


# ─────────────────────────────────────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────


def _prep_samples(golden_dataset: dict):
    """
    Returns only samples with actual_response populated.
    Truncates contexts and limits the number of chunks.
    """

    valid = []

    for s in golden_dataset["rag_samples"]:
        response = s.get(
            "actual_response",
            "",
        ).strip()

        if not response:
            continue

        raw_contexts = s.get("actual_contexts") or s.get("relevant_contexts") or []

        contexts = [c[:CONTEXT_TRUNCATE] for c in raw_contexts[:CONTEXT_LIMIT]]

        valid.append(
            {
                **s,
                "actual_contexts": contexts,
            }
        )

    return valid


def _score_df(
    metric_key: str,
    samples: list,
    scores,
) -> pd.DataFrame:

    return pd.DataFrame(
        [
            {
                "question": s["question"][:65],
                metric_key: round(
                    float(r.value),
                    3,
                ),
            }
            for s, r in zip(samples, scores)
        ]
    )


# ─────────────────────────────────────────────────────────────────────────────
# BATCH SCORING
# ─────────────────────────────────────────────────────────────────────────────


async def _batched_score(
    metric,
    inputs: list,
    samples: list,
    status_cb=None,
    label: str = "",
) -> list:
    """
    Runs metric scoring in small batches.
    """

    all_scores = []

    batches = [
        inputs[i : i + GENERAL_BATCH_SIZE]
        for i in range(
            0,
            len(inputs),
            GENERAL_BATCH_SIZE,
        )
    ]

    for b_idx, batch in enumerate(batches):
        if b_idx > 0:
            await _cooldown(
                COOLDOWN_MINI,
                f"{label} batch {b_idx}",
                status_cb,
            )

        scores = await metric.abatch_score(batch)

        all_scores.extend(scores)

    return all_scores


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 1 — FAITHFULNESS
# ─────────────────────────────────────────────────────────────────────────────


async def _run_faithfulness(
    samples,
    judge_llm,
    status_cb=None,
):

    if status_cb:
        status_cb(f"🧪 Exp 1/6 — Faithfulness ({len(samples)} samples)...")

    with logfire.span("🧪 Exp 1 — Faithfulness"):
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            Faithfulness(llm=judge_llm),
            inputs,
            samples,
            status_cb,
            "Faithfulness",
        )

        df = _score_df(
            "faithfulness",
            samples,
            scores,
        )

        _save_metric_result(
            "faithfulness",
            df,
        )

        logfire.info(
            "🧪 Faithfulness done",
            avg=round(
                df["faithfulness"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 2 — ANSWER RELEVANCY
# ─────────────────────────────────────────────────────────────────────────────


async def _run_answer_relevancy(
    samples,
    judge_llm,
    embeddings,
    status_cb=None,
):

    if status_cb:
        status_cb(f"🧪 Exp 2/6 — Answer Relevancy ({len(samples)} samples)...")

    with logfire.span("🧪 Exp 2 — Answer Relevancy"):
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            AnswerRelevancy(
                llm=judge_llm,
                embeddings=embeddings,
            ),
            inputs,
            samples,
            status_cb,
            "Answer Relevancy",
        )

        df = _score_df(
            "answer_relevancy",
            samples,
            scores,
        )

        _save_metric_result(
            "answer_relevancy",
            df,
        )

        logfire.info(
            "🧪 Answer Relevancy done",
            avg=round(
                df["answer_relevancy"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 3 — CONTEXT PRECISION
# ─────────────────────────────────────────────────────────────────────────────


async def _run_context_precision(
    samples,
    judge_llm,
    status_cb=None,
):

    if status_cb:
        status_cb(f"🧪 Exp 3/6 — Context Precision ({len(samples)} samples)...")

    with logfire.span("🧪 Exp 3 — Context Precision"):
        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            ContextPrecision(llm=judge_llm),
            inputs,
            samples,
            status_cb,
            "Context Precision",
        )

        df = _score_df(
            "context_precision",
            samples,
            scores,
        )

        _save_metric_result(
            "context_precision",
            df,
        )

        logfire.info(
            "🧪 Context Precision done",
            avg=round(
                df["context_precision"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 4 — CONTEXT RECALL
# ─────────────────────────────────────────────────────────────────────────────


async def _run_context_recall(
    samples,
    judge_llm,
    status_cb=None,
):

    if status_cb:
        status_cb(f"🧪 Exp 4/6 — Context Recall ({len(samples)} samples)...")

    with logfire.span("🧪 Exp 4 — Context Recall"):
        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            ContextRecall(llm=judge_llm),
            inputs,
            samples,
            status_cb,
            "Context Recall",
        )

        df = _score_df(
            "context_recall",
            samples,
            scores,
        )

        _save_metric_result(
            "context_recall",
            df,
        )

        logfire.info(
            "🧪 Context Recall done",
            avg=round(
                df["context_recall"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 5 — ANSWER CORRECTNESS
# ─────────────────────────────────────────────────────────────────────────────


async def _run_answer_correctness(
    samples,
    judge_llm,
    embeddings,
    status_cb=None,
):

    if status_cb:
        status_cb("🧪 Exp 5/6 — Answer Correctness...")

    with logfire.span("🧪 Exp 5 — Answer Correctness"):
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "reference": s["reference"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            AnswerCorrectness(
                llm=judge_llm,
                embeddings=embeddings,
            ),
            inputs,
            samples,
            status_cb,
            "Answer Correctness",
        )

        df = _score_df(
            "answer_correctness",
            samples,
            scores,
        )

        _save_metric_result(
            "answer_correctness",
            df,
        )

        logfire.info(
            "🧪 Answer Correctness done",
            avg=round(
                df["answer_correctness"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 6 — TOOL CORRECTNESS
# ─────────────────────────────────────────────────────────────────────────────


def _run_tool_correctness(samples):

    with logfire.span("🧪 Exp 6 — Tool Correctness"):
        tool_rows = []

        for s in samples:
            called = set(s.get("actual_tools_called") or [])

            expected = set(s.get("expected_tools") or [])

            union = len(called | expected)

            score = len(called & expected) / union if union > 0 else 0.0

            tool_rows.append(
                {
                    "question": s["question"][:65],
                    "tool_correctness": round(
                        score,
                        3,
                    ),
                }
            )

        df = pd.DataFrame(tool_rows)

        _save_metric_result(
            "tool_correctness",
            df,
        )

        logfire.info(
            "🧪 Tool Correctness done",
            avg=round(
                df["tool_correctness"].mean(),
                3,
            ),
        )

        return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — RUN ALL METRICS
# ─────────────────────────────────────────────────────────────────────────────


async def run_all_metrics(
    golden_dataset: dict,
    status_cb=None,
) -> dict:
    """
    Runs all 6 evaluation experiments.

    Previously completed experiments are restored from JSON.
    Only missing experiments are executed.
    Each completed experiment is saved immediately.
    """

    samples = _prep_samples(golden_dataset)

    if not samples:
        raise ValueError("No samples with actual_response found. Run Phase 1 first.")

    # Restore previously completed experiments
    results = load_saved_metric_results()

    completed = len(results)

    if status_cb:
        status_cb(f"♻️ Restored {completed}/6 previously completed experiments.")

    logfire.info(
        "Metric experiment recovery",
        restored=completed,
        remaining=6 - completed,
    )

    # If all experiments are already saved, do not call OpenAI.
    if len(results) == 6:
        if status_cb:
            status_cb("✅ All 6 experiments restored. No API calls required.")

        return results

    # Build judge only if LLM-based experiments remain.
    llm_metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]

    missing_llm_metrics = [key for key in llm_metrics if key not in results]

    judge_llm = None
    ragas_embeddings = None

    if missing_llm_metrics:
        judge_llm, ragas_embeddings = _build_judge()

    with logfire.span(
        "🧪 Eval Phase 2 — All Metrics",
        total_samples=len(samples),
    ):
        # EXPERIMENT 1 — FAITHFULNESS

        if "faithfulness" not in results:
            results["faithfulness"] = await _run_faithfulness(
                samples,
                judge_llm,
                status_cb,
            )

            await _cooldown(
                COOLDOWN_STANDARD,
                "Faithfulness",
                status_cb,
            )

        else:
            logfire.info("Skipping saved Faithfulness experiment.")

        # EXPERIMENT 2 — ANSWER RELEVANCY

        if "answer_relevancy" not in results:
            results["answer_relevancy"] = await _run_answer_relevancy(
                samples,
                judge_llm,
                ragas_embeddings,
                status_cb,
            )

            await _cooldown(
                COOLDOWN_STANDARD,
                "Answer Relevancy",
                status_cb,
            )

        else:
            logfire.info("Skipping saved Answer Relevancy experiment.")

        # EXPERIMENT 3 — CONTEXT PRECISION

        if "context_precision" not in results:
            results["context_precision"] = await _run_context_precision(
                samples,
                judge_llm,
                status_cb,
            )

            await _cooldown(
                COOLDOWN_STANDARD,
                "Context Precision",
                status_cb,
            )

        else:
            logfire.info("Skipping saved Context Precision experiment.")

        # EXPERIMENT 4 — CONTEXT RECALL

        if "context_recall" not in results:
            results["context_recall"] = await _run_context_recall(
                samples,
                judge_llm,
                status_cb,
            )

            await _cooldown(
                COOLDOWN_STANDARD,
                "Context Recall",
                status_cb,
            )

        else:
            logfire.info("Skipping saved Context Recall experiment.")

        # EXPERIMENT 5 — ANSWER CORRECTNESS

        if "answer_correctness" not in results:
            results["answer_correctness"] = await _run_answer_correctness(
                samples,
                judge_llm,
                ragas_embeddings,
                status_cb,
            )

            await _cooldown(
                COOLDOWN_STANDARD,
                "Answer Correctness",
                status_cb,
            )

        else:
            logfire.info("Skipping saved Answer Correctness experiment.")

        # EXPERIMENT 6 — TOOL CORRECTNESS

        if "tool_correctness" not in results:
            if status_cb:
                status_cb("⚡ Exp 6/6 — Tool Correctness (zero LLM calls)...")

            results["tool_correctness"] = _run_tool_correctness(samples)

        else:
            logfire.info("Skipping saved Tool Correctness experiment.")

        if status_cb:
            status_cb("✅ All 6 experiments complete!")

    return results
