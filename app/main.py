# # ============================================================
# # CRITICAL: Configure Logfire before importing application modules
# # ============================================================

# import os
# import re

# import logfire
# from dotenv import load_dotenv

# load_dotenv()
# logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# # Application imports
# from fastapi import FastAPI, Response
# from fastapi.responses import JSONResponse
# from pydantic import BaseModel
# from typing import Optional

# from app.agents.graph import rag_agent
# from app.guardrails import initialize_rails, guard


# # ============================================================
# # FastAPI Application
# # ============================================================

# app = FastAPI(title="Enterprise Agentic RAG API")


# # ============================================================
# # Request Schema
# # ============================================================


# class QueryRequest(BaseModel):
#     q: str
#     thread_id: Optional[str] = "default_user"


# # ============================================================
# # Response Sanitization
# # ============================================================


# def sanitize_rail_response(response: str | None) -> str:
#     """
#     Remove internal reasoning tags before returning
#     guardrail responses to API consumers.
#     """

#     if not response:
#         return "I cannot process this request."

#     response = re.sub(
#         r"<think>.*?</think>",
#         "",
#         response,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     return response.strip()


# # ============================================================
# # Startup
# # ============================================================


# @app.on_event("startup")
# def startup_event():
#     initialize_rails()


# # ============================================================
# # Home
# # ============================================================


# @app.get("/")
# def home():
#     return {"message": "Enterprise LangGraph RAG API is live."}


# # ============================================================
# # Independent Guardrails Evaluation Endpoint
# # ============================================================


# @app.post("/guardrails/check")
# def check_guardrails(request: QueryRequest):
#     """
#     Evaluate guardrails without executing the RAG pipeline.
#     """

#     try:
#         rail_fired, rail_response = guard(request.q)

#         return {
#             "question": request.q,
#             "blocked": rail_fired,
#             "decision": "BLOCK" if rail_fired else "PASS",
#             "message": (
#     sanitize_rail_response(rail_response)
#     if rail_fired
#     else "Request passed guardrails."
# ),
#             "status": "success",
#         }

#     except Exception:
#         logfire.exception("Guardrails evaluation endpoint failed")

#         return {
#             "question": request.q,
#             "blocked": True,
#             "decision": "ERROR",
#             "message": "Guardrails evaluation failed.",
#             "status": "error",
#         }


# # ============================================================
# # Graph Visualization
# # ============================================================


# @app.get("/graph")
# def get_graph_image():
#     """
#     Return the Mermaid image of the agent workflow.
#     """

#     try:
#         png_bytes = rag_agent.get_graph().draw_mermaid_png()

#         return Response(
#             content=png_bytes,
#             media_type="image/png",
#         )

#     except Exception as e:
#         logfire.exception("Graph visualization failed")

#         return {"error": f"Could not generate graph image: {e}"}


# # ============================================================
# # Main RAG Query Endpoint
# # ============================================================


# @app.post("/query")
# def query(request: QueryRequest):
#     """
#     Execute the LangGraph RAG flow with conversation memory.
#     """

#     q = request.q
#     thread_id = request.thread_id

#     initial_state = {
#         "messages": [{"role": "user", "content": q}],
#         "current_query": q,
#         "documents": [],
#         "plan": ["Start"],
#         "status": "Initializing Graph...",
#     }

#     config = {"configurable": {"thread_id": thread_id}}

#     try:
#         # Gate 1: NeMo Guardrails
#         rail_fired, rail_response = guard(q)

#         if rail_fired:
#             logfire.info(
#                 "Request stopped by guardrails",
#                 thread_id=thread_id,
#             )

#             return {
#                 "question": q,
#                 "answer": sanitize_rail_response(rail_response),
#                 "thought_process": [
#                     "Intent: Guardrails Fired",
#                     "Retrieval: Skipped",
#                 ],
#                 "status": "Blocked by guardrails.",
#                 "sources": [],
#             }

#         # Gate 2: LangGraph RAG pipeline
#         final_output = rag_agent.invoke(
#             initial_state,
#             config=config,
#         )

#         return {
#             "question": q,
#             "answer": final_output.get("final_answer"),
#             "thought_process": final_output.get("plan"),
#             "status": final_output.get("status"),
#             "sources": final_output.get("documents", []),
#         }

#     except Exception:
#         logfire.exception(
#             "Backend execution failed",
#             thread_id=thread_id,
#         )

#         return {
#             "question": q,
#             "answer": (
#                 "I apologize, but I encountered an internal "
#                 "error while processing your request. "
#                 "Please try again later."
#             ),
#             "thought_process": ["Error encountered during execution."],
#             "status": "error",
#             "sources": [],
#         }


# ============================================================
# CRITICAL: Configure Logfire before importing application modules
# ============================================================

import os
import re

import logfire
from dotenv import load_dotenv

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# ============================================================
# Application Imports
# ============================================================

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(title="Enterprise Agentic RAG API")


# ============================================================
# Request Schema
# ============================================================


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


# ============================================================
# Response Sanitization
# ============================================================


def sanitize_rail_response(response: str | None) -> str:
    """
    Remove internal reasoning tags before returning
    guardrail responses to API consumers.
    """

    if not response:
        return "I cannot process this request."

    response = re.sub(
        r"<think>.*?</think>",
        "",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )

    return response.strip()


# ============================================================
# Startup
# ============================================================


@app.on_event("startup")
def startup_event():
    initialize_rails()


# ============================================================
# Home Endpoint
# ============================================================


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


# ============================================================
# Independent Guardrails Evaluation Endpoint
# ============================================================


@app.post("/guardrails/check")
def check_guardrails(request: QueryRequest):
    """
    Evaluate guardrails without executing the RAG pipeline.
    """

    try:
        rail_fired, rail_response = guard(request.q)

        return {
            "question": request.q,
            "blocked": rail_fired,
            "decision": "BLOCK" if rail_fired else "PASS",
            "message": (
                sanitize_rail_response(rail_response)
                if rail_fired
                else "Request passed guardrails."
            ),
            "status": "success",
        }

    except Exception:
        logfire.exception("Guardrails evaluation endpoint failed")

        return JSONResponse(
            status_code=500,
            content={
                "question": request.q,
                "blocked": True,
                "decision": "ERROR",
                "message": "Guardrails evaluation failed.",
                "status": "error",
            },
        )


# ============================================================
# Graph Visualization Endpoint
# ============================================================


@app.get("/graph")
def get_graph_image():
    """
    Return the Mermaid image of the agent workflow.
    """

    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()

        return Response(
            content=png_bytes,
            media_type="image/png",
        )

    except Exception:
        logfire.exception("Graph visualization failed")

        return JSONResponse(
            status_code=500,
            content={"error": "Could not generate graph image."},
        )


# ============================================================
# Main RAG Query Endpoint
# ============================================================


@app.post("/query")
def query(request: QueryRequest):
    """
    Execute the LangGraph RAG flow with conversation memory.
    """

    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [
            {
                "role": "user",
                "content": q,
            }
        ],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
    }

    config = {"configurable": {"thread_id": thread_id}}

    try:
        # ----------------------------------------------------
        # Gate 1: NeMo Guardrails
        # ----------------------------------------------------

        rail_fired, rail_response = guard(q)

        if rail_fired:
            logfire.info(
                "Request stopped by guardrails",
                thread_id=thread_id,
            )

            return {
                "question": q,
                "answer": sanitize_rail_response(rail_response),
                "thought_process": [
                    "Intent: Guardrails Fired",
                    "Retrieval: Skipped",
                ],
                "status": "Blocked by guardrails.",
                "sources": [],
            }

        # ----------------------------------------------------
        # Gate 2: LangGraph RAG Pipeline
        # ----------------------------------------------------

        final_output = rag_agent.invoke(
            initial_state,
            config=config,
        )

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
        }

    except Exception:
        logfire.exception(
            "Backend execution failed",
            thread_id=thread_id,
        )

        return JSONResponse(
            status_code=500,
            content={
                "question": q,
                "answer": (
                    "I apologize, but I encountered an internal "
                    "error while processing your request. "
                    "Please try again later."
                ),
                "thought_process": ["Error encountered during execution."],
                "status": "error",
                "sources": [],
            },
        )
