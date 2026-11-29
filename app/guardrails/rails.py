
import logfire
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails

from app.config import settings
from app.guardrails.colang_rules import (
    COLANG_CONTENT,
    YAML_CONTENT,
    SECURITY_RAIL_INDICATORS,
    DOMAIN_RAIL_INDICATORS,
    CONVERSATION_RAIL_INDICATORS,
)


_rails: LLMRails | None = None

SAFE_FALLBACK_MESSAGE = (
    "I'm unable to safely process this request right now. "
    "Please try again later."
)


def initialize_rails() -> None:
    """
    Initialize NeMo Guardrails at application startup.

    If initialization fails, the exception is raised so the application
    does not silently operate without the guardrail layer.
    """
    global _rails

    try:
        guard_llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model="openai/gpt-oss-20b",
            temperature=0,
        )

        config = RailsConfig.from_content(
            colang_content=COLANG_CONTENT,
            yaml_content=YAML_CONTENT,
        )

        _rails = LLMRails(config, llm=guard_llm)

        logfire.info(
            "NeMo Guardrails initialized",
            model="openai/gpt-oss-20b",
        )

    except Exception:
        _rails = None

        logfire.exception("Guardrails initialization failed")

        raise


def _contains_indicators(
    content: str,
    indicators: list[str],
) -> bool:
    """
    Check whether content contains any indicator.

    Matching is case-insensitive.
    """
    content_lower = content.lower()

    return any(
        indicator.lower() in content_lower
        for indicator in indicators
    )


def guard(message: str) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo Guardrails gate.

    Returns:
        (True, rail_response)
            A rail fired. Stop the RAG pipeline and return the rail response.

        (False, None)
            No known rail response was detected. Continue to RAG.

    Fail-safe behavior:
        If guardrails are unavailable or execution fails,
        block the request rather than silently allowing it.
    """

    # 1. Validate input
    if not message or not message.strip():

        logfire.warning("Empty user input received")

        return True, "Please enter a valid question."

    # 2. Prevent excessively large inputs
    if len(message) > 5000:

        logfire.warning(
            "Input rejected due to length",
            input_length=len(message),
        )

        return True, (
            "Your question is too long. "
            "Please shorten it and try again."
        )

    # 3. Fail safely if guardrails are unavailable
    if _rails is None:

        logfire.error(
            "Guardrails unavailable — request blocked"
        )

        return True, SAFE_FALLBACK_MESSAGE

    # 4. Run NeMo Guardrails
    with logfire.span("Guardrails Check"):

        try:

            result = _rails.generate(
                messages=[
                    {
                        "role": "user",
                        "content": message,
                    }
                ]
            )

            # Extract assistant response
            if isinstance(result, dict):
                content = result.get("content", "")
            else:
                content = str(result)

            content = str(content).strip()

            # 5. Detect rail categories separately
            security_fired = _contains_indicators(
                content,
                SECURITY_RAIL_INDICATORS,
            )

            domain_fired = _contains_indicators(
                content,
                DOMAIN_RAIL_INDICATORS,
            )

            conversation_fired = _contains_indicators(
                content,
                CONVERSATION_RAIL_INDICATORS,
            )

            # 6. Structured observability in Logfire
            logfire.info(
                "Guardrail classification completed",
                security_rail_fired=security_fired,
                domain_rail_fired=domain_fired,
                conversation_rail_fired=conversation_fired,
                query_preview=message[:80],
            )

            # 7. Stop RAG whenever any known rail fires
            if (
                security_fired
                or domain_fired
                or conversation_fired
            ):

                return True, content

            # 8. No known rail response detected
            logfire.info(
                "Guardrails passed — proceeding to RAG",
                query_preview=message[:80],
            )

            return False, None

        except Exception:

            # Fail closed on execution failure
            logfire.exception(
                "Guardrail execution failed — request blocked"
            )

            return True, SAFE_FALLBACK_MESSAGE
