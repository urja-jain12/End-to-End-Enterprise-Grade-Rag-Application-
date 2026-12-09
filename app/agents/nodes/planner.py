# from app.agents.state import AgentState
# from app.gateway.client import get_langchain_llm
# import logfire

# # Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
# llm = get_langchain_llm(feature="planner")


# def planner_node(state: AgentState):
#     """
#     The Planner determines if a search is needed based on the ENTIRE conversation.
#     """
#     # Get the conversation history (excluding the latest message)
#     history = ""
#     for msg in state["messages"][:-1]:
#         role = "User" if msg["role"] == "user" else "Assistant"
#         history += f"{role}: {msg['content']}\n"

#     user_message = state["messages"][-1]["content"] if state["messages"] else ""

#     prompt = f"""
#     You are an intelligent Assistant Planner. 
#     Analyze the conversation history and the latest user message.
    
#     CONVERSATION HISTORY:
#     {history}
    
#     LATEST MESSAGE:
#     "{user_message}"
    
#     Task:
#     1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
#     2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.
    
#     Output ONLY 'CONVERSATIONAL' or the search query.
#     """

#     with logfire.span("🧠 Planner Decision"):
#         decision = llm.invoke(prompt).content.strip()
#         logfire.info(f"Intent identified: {decision}")

#     if decision == "CONVERSATIONAL":
#         return {
#             "current_query": "CONVERSATIONAL",
#             "status": "Handling conversationally (using memory)...",
#             "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
#         }

#     return {
#         "current_query": decision,
#         "status": f"Technical research needed. Searching for: {decision}",
#         "plan": ["Intent: Technical", f"Search Term: {decision}"],
#     }


from app.agents.state import AgentState
from app.gateway.client import get_langchain_llm
import logfire


llm = get_langchain_llm(feature="planner")

REFUSAL_INDICATORS = [
    "i'm sorry, but i can't",
    "i cannot help with that",
    "i can't help with that",
    "unable to assist",
    "cannot assist with",
]


def planner_node(state: AgentState):
    """
    Determines whether a query needs technical retrieval
    or can be handled conversationally.
    """

    messages = state.get("messages", [])

    history = ""

    for msg in messages[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = (
        messages[-1]["content"] if messages else ""
    )

    prompt = f"""
You are an intelligent Assistant Planner.

Analyze the conversation history and latest user message.

CONVERSATION HISTORY:
{history}

LATEST MESSAGE:
{user_message}

RULES:

1. For greetings, general conversation, or questions
   answerable using conversation history, output exactly:
   CONVERSATIONAL

2. For technical questions about Kubernetes, Intel,
   or Networking that require documentation, output
   only a refined search query.

3. Do not answer the user's question.
4. Do not generate a refusal message.
5. Do not generate explanations.
6. Output only CONVERSATIONAL or a search query.
"""

    with logfire.span("Planner Decision"):

        try:
            response = llm.invoke(prompt)
            decision = str(response.content).strip()

            logfire.info(
                "Planner raw decision",
                decision=decision[:150],
            )

            normalized = decision.strip().upper()

            # Exact conversational response
            if normalized == "CONVERSATIONAL":
                return {
                    "current_query": "CONVERSATIONAL",
                    "status": "Handling conversationally.",
                    "plan": [
                        "Intent: Conversational",
                        "Retrieval: Skipped",
                    ],
                }

            # Never send an LLM refusal to Qdrant
            if any(
                phrase in decision.lower()
                for phrase in REFUSAL_INDICATORS
            ):
                logfire.warning(
                    "Planner returned refusal instead of a search query."
                )

                return {
                    "current_query": "CONVERSATIONAL",
                    "status": "Planner returned an invalid refusal.",
                    "plan": [
                        "Intent: Invalid planner output",
                        "Retrieval: Skipped",
                    ],
                }

            # Reject empty or malformed output
            if not decision or len(decision) > 500:
                logfire.warning("Invalid planner output.")

                return {
                    "current_query": "CONVERSATIONAL",
                    "status": "Invalid planner output.",
                    "plan": [
                        "Intent: Fallback",
                        "Retrieval: Skipped",
                    ],
                }

            return {
                "current_query": decision,
                "status": f"Technical research needed: {decision}",
                "plan": [
                    "Intent: Technical",
                    f"Search Term: {decision}",
                ],
            }

        except Exception:
            logfire.exception("Planner execution failed")
            raise
