# import logfire
# from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
# from langchain_openai import ChatOpenAI

# from app.config import settings


# portkey_client = Portkey(
#     api_key=settings.PORTKEY_API_KEY, config=settings.PORTKEY_CONFIG_ID
# )


# def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:

#     return ChatOpenAI(
#         api_key=settings.PORTKEY_API_KEY,
#         base_url=PORTKEY_GATEWAY_URL,
#         model="openai/gpt-oss-120b",
#         temperature=0,
#         default_headers=createHeaders(
#             api_key=settings.PORTKEY_API_KEY,
#             config=settings.PORTKEY_CONFIG_ID,
#             metadata={
#                 "feature": feature,
#                 "_user": "rag-system",
#                 "environment": "production",
#             },
#         ),
#     )


# def extract_cache_status(response) -> str:
#     """
#     Pull x-portkey-cache-status from the Portkey native client response headers.
#     Tries multiple attribute paths defensively — returns 'MISS' if not found.
#     """
#     for attr in ("_raw_response", "_response", "_http_response"):
#         raw = getattr(response, attr, None)
#         if raw is not None:
#             status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
#             if status:
#                 return status.upper()
#     return "MISS"


from langchain_groq import ChatGroq

from app.config import settings


def get_langchain_llm(feature: str = "rag") -> ChatGroq:
    """
    Creates a Groq-powered LangChain LLM.

    Args:
        feature: Retained for compatibility with existing
                 planner and responder modules.

    Returns:
        Configured ChatGroq instance.
    """

    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model="openai/gpt-oss-120b",
        temperature=0,
    )
