# import logfire

# from app.agents.state import AgentState
# from app.gateway.client import get_langchain_llm

# llm = get_langchain_llm(feature="responder")


# def generate_node(state: AgentState):
#     """
#     Generates conversational or technical RAG responses
#     using the Groq LLM.
#     """

#     query = state["current_query"]

#     history_str = ""
#     for msg in state["messages"][:-1]:
#         role = "User" if msg["role"] == "user" else "Assistant"
#         history_str += f"{role}: {msg['content']}\n"

#     user_msg = (
#         state["messages"][-1]["content"]
#         if state["messages"]
#         else ""
#     )

#     if query == "CONVERSATIONAL":
#         logfire.info("Generating conversational response using memory.")

#         prompt = f"""
# You are a friendly and helpful Enterprise AI Assistant.

# Answer the user's latest message using the conversation history.

# CONVERSATION HISTORY:
# {history_str}

# LATEST MESSAGE:
# {user_msg}
# """

#     else:
#         logfire.info("Generating technical RAG response.")

#         max_context_chars = 25000
#         full_context = ""

#         for doc in state.get("documents", []):
#             if len(full_context) + len(doc) <= max_context_chars:
#                 full_context += doc + "\n\n"
#             else:
#                 logfire.warning("Context truncated to fit LLM limits.")
#                 break

#         prompt = f"""
# You are a Senior Technical Architect.

# Answer the question using the technical context provided.
# If the answer is not present in the context, clearly say so.

# TECHNICAL CONTEXT:
# {full_context}

# CONVERSATION HISTORY:
# {history_str}

# USER QUESTION:
# {user_msg}
# """

#     with logfire.span("LLM Synthesis"):
#         try:
#             response = llm.invoke(prompt)
#             content = response.content

#             logfire.info("Response successfully generated via Groq.")

#             return {
#                 "final_answer": content,
#                 "status": "Response generated via Groq.",
#                 "messages": [
#                     {"role": "assistant", "content": content}
#                 ]
#             }

#         except Exception as e:
#             logfire.error(f"LLM Generation failed: {e}")
#             raise

import logfire

from app.agents.state import AgentState
from app.gateway.client import get_langchain_llm


# Initialize Groq LLM
llm = get_langchain_llm(feature="responder")


def generate_node(state: AgentState):
    """
    Generates responses using:
    1. Conversation history for conversational queries.
    2. Retrieved documentation context for technical queries.

    Uses Groq directly instead of Portkey.
    """

    query = state["current_query"]
    messages = state.get("messages", [])

    # Build conversation history
    history_str = ""

    for msg in messages[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    # Get latest user message
    user_msg = messages[-1]["content"] if messages else ""

    # Conversational response
    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")

        prompt = f"""
You are a friendly and helpful Enterprise AI Assistant.

Answer the user's latest message using the conversation history.

Instructions:
- Be friendly and helpful.
- Maintain conversational context.
- Give clear and concise answers.
- Do not unnecessarily repeat previous responses.

CONVERSATION HISTORY:
{history_str}

LATEST USER MESSAGE:
{user_msg}

YOUR RESPONSE:
"""

    # Technical RAG response
    else:
        logfire.info("Generating technical RAG response.")

        max_context_chars = 25000
        full_context = ""

        documents = state.get("documents", [])

        for doc in documents:
            doc = str(doc)

            if len(full_context) + len(doc) + 2 <= max_context_chars:
                full_context += doc + "\n\n"

            else:
                logfire.warning("Context truncated to fit LLM limits.")
                break

        prompt = f"""
You are a Senior Technical Architect and Enterprise AI Assistant.

Answer the user's question using the technical context provided.

Instructions:
- Use the provided technical context as the primary source.
- Give accurate and technically detailed answers.
- Do not invent information.
- If the answer is not available in the context, clearly mention it.
- Use conversation history when relevant.
- Structure complex answers using headings and bullet points.

TECHNICAL CONTEXT:
{full_context}

CONVERSATION HISTORY:
{history_str}

USER QUESTION:
{user_msg}

YOUR RESPONSE:
"""

    # Generate response using Groq
    with logfire.span("LLM Synthesis"):
        try:
            response = llm.invoke(prompt)

            content = response.content

            if not isinstance(content, str):
                content = str(content)

            logfire.info("Response successfully generated via Groq.")

            return {
                "final_answer": content,
                "status": "Response generated via Groq.",
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")

            raise
