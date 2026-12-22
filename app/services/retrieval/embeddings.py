import time
import requests
import logfire

from app.config import settings


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 32
MAX_RETRIES = 4

JINA_API_URL = "https://api.jina.ai/v1/embeddings"

_session = requests.Session()


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------


def _validate_configuration():
    if not settings.JINA_API_KEY:
        raise ValueError("JINA_API_KEY is missing from environment.")

    if not settings.JINA_EMBEDDING_MODEL:
        raise ValueError("JINA_EMBEDDING_MODEL is not configured.")

    if settings.JINA_EMBEDDING_DIM <= 0:
        raise ValueError("JINA_EMBEDDING_DIM must be positive.")


# --------------------------------------------------
# CORE JINA API CALL
# --------------------------------------------------


def _request_embeddings(
    texts: list[str],
    task: str,
) -> list[list[float]]:

    _validate_configuration()

    if not texts:
        return []

    payload = {
        "model": settings.JINA_EMBEDDING_MODEL,
        "input": texts,
        "dimensions": settings.JINA_EMBEDDING_DIM,
        "task": task,
    }

    headers = {
        "Authorization": f"Bearer {settings.JINA_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = _session.post(
                JINA_API_URL,
                headers=headers,
                json=payload,
                timeout=(15, 90),
            )

            response.raise_for_status()

            result = response.json()

            data = result.get("data", [])

            if len(data) != len(texts):
                raise RuntimeError(
                    f"Jina returned {len(data)} embeddings "
                    f"for {len(texts)} input texts."
                )

            # Preserve the original input order.
            data.sort(key=lambda item: item["index"])

            embeddings = [item["embedding"] for item in data]

            for index, vector in enumerate(embeddings):
                if len(vector) != settings.JINA_EMBEDDING_DIM:
                    raise RuntimeError(
                        f"Unexpected embedding dimension at index {index}: "
                        f"{len(vector)}; expected "
                        f"{settings.JINA_EMBEDDING_DIM}."
                    )

            return embeddings

        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None

            # Retry rate limits and temporary server failures.
            if status_code in (429, 500, 502, 503, 504):
                if attempt < MAX_RETRIES - 1:
                    wait = 2**attempt

                    logfire.warning(
                        f"Jina API temporary error {status_code}. Retrying in {wait}s."
                    )

                    time.sleep(wait)
                    continue

            logfire.error(f"Jina API HTTP error: {exc}")
            raise

        except requests.exceptions.RequestException as exc:
            if attempt < MAX_RETRIES - 1:
                wait = 2**attempt

                logfire.warning(f"Jina connection error: {exc}. Retrying in {wait}s.")

                time.sleep(wait)
                continue

            logfire.error(f"Jina connection failed: {exc}")
            raise

    raise RuntimeError("Jina embedding request failed after retries.")


# --------------------------------------------------
# PUBLIC API
# --------------------------------------------------


def get_embedding_dim() -> int:
    """Return configured Jina embedding dimension."""
    _validate_configuration()
    return settings.JINA_EMBEDDING_DIM


def embed_query(query: str) -> list[float]:
    """Generate query embedding using Jina retrieval.query task."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    embeddings = _request_embeddings(
        texts=[query],
        task="retrieval.query",
    )

    return embeddings[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate document embeddings using Jina retrieval.passage task."""

    if not texts:
        return []

    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]

        with logfire.span(
            "Jina Embedding Batch",
            model=settings.JINA_EMBEDDING_MODEL,
            start=start,
            size=len(batch),
        ):
            batch_embeddings = _request_embeddings(
                texts=batch,
                task="retrieval.passage",
            )

            all_embeddings.extend(batch_embeddings)

    if len(all_embeddings) != len(texts):
        raise RuntimeError("Embedding count does not match input text count.")

    return all_embeddings
