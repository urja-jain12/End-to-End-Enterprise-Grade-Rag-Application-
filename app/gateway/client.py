
from langchain_openai import ChatOpenAI

from app.config import settings


def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:
    """
    Creates an OpenAI-powered LangChain LLM.

    Args:
        feature: Retained for compatibility with planner
                 and responder modules.

    Returns:
        Configured ChatOpenAI instance.
    """

    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing.")

    return ChatOpenAI(
        api_key=settings.OPENAI_API_KEY,
        model=settings.OPENAI_MODEL,
        temperature=0,
    )
