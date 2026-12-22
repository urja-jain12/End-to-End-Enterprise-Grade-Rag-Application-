import os
from dotenv import load_dotenv, find_dotenv


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv(find_dotenv(usecwd=True))


class Settings:
    # --------------------------------------------------
    # OPENAI LLM
    # --------------------------------------------------

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    # --------------------------------------------------
    # JINA EMBEDDINGS
    # --------------------------------------------------

    JINA_API_KEY = os.getenv("JINA_API_KEY", "")

    JINA_EMBEDDING_MODEL = os.getenv(
        "JINA_EMBEDDING_MODEL",
        "jina-embeddings-v4",
    )

    JINA_EMBEDDING_DIM = int(os.getenv("JINA_EMBEDDING_DIM", "768"))

    # --------------------------------------------------
    # VECTOR DATABASE - QDRANT
    # --------------------------------------------------

    QDRANT_URL = os.getenv("QDRANT_URL", "")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

    QDRANT_COLLECTION = os.getenv(
        "QDRANT_COLLECTION",
        "enterprise_rag_jina",
    )

    # --------------------------------------------------
    # RERANKING - JINA
    # --------------------------------------------------

    JINA_RERANKER_MODEL = os.getenv(
        "JINA_RERANKER_MODEL",
        "jina-reranker-v2-base-multilingual",
    )

    # --------------------------------------------------
    # OBSERVABILITY - LANGSMITH
    # --------------------------------------------------

    LANGSMITH_TRACING = os.getenv(
        "LANGSMITH_TRACING",
        "false",
    )

    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

    LANGSMITH_PROJECT = os.getenv(
        "LANGSMITH_PROJECT",
        "production_agentic_rag",
    )

    LANGSMITH_ENDPOINT = os.getenv(
        "LANGSMITH_ENDPOINT",
        "https://api.smith.langchain.com",
    )

    # --------------------------------------------------
    # LOGFIRE
    # --------------------------------------------------

    LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN", "")


# --------------------------------------------------
# INITIALIZE SETTINGS
# --------------------------------------------------

settings = Settings()


# --------------------------------------------------
# LANGCHAIN ENVIRONMENT CONFIGURATION
# --------------------------------------------------

os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGSMITH_TRACING
os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY
os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
