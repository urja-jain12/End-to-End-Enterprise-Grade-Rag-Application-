import hmac
import os
import re
from typing import Optional

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

from app.agents.graph import rag_agent
from app.db import (
    initialize_database,
    get_history,
    save_turn,
    create_approval,
    list_approvals,
    decide_approval,
)
from app.guardrails import initialize_rails, guard


app = FastAPI(title="Enterprise Agentic RAG API")


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


class ApprovalDecisionRequest(BaseModel):
    decision: str


def sanitize_rail_response(response: str | None) -> str:
    if not response:
        return "I cannot process this request."

    response = re.sub(
        r"<think>.*?</think>",
        "",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )

    return response.strip()


def verify_admin(x_admin_key: str | None):
    expected_key = os.getenv("ADMIN_API_KEY", "")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Admin API is not configured. Set ADMIN_API_KEY.",
        )

    if not x_admin_key or not hmac.compare_digest(
        x_admin_key,
        expected_key,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing admin API key.",
        )


@app.on_event("startup")
def startup_event():
    initialize_database()
    initialize_rails()
    logfire.info("Application startup completed.")


@app.get("/")
def home():
    return {
        "message": "Enterprise LangGraph RAG API is live.",
        "database_memory": "enabled",
        "hitl": "enabled",
    }


@app.post("/guardrails/check")
def check_guardrails(request: QueryRequest):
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


@app.get("/graph")
def get_graph_image():
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()

        from fastapi import Response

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


@app.post("/query")
def query(request: QueryRequest):
    q = request.q.strip()
    thread_id = request.thread_id or "default_user"

    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        # Gate 1: NeMo Guardrails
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

        # Gate 2: Human-in-the-loop approval
        approval_keywords = (
            "delete",
            "export",
            "send to",
            "update policy",
        )

        if any(keyword in q.lower() for keyword in approval_keywords):
            approval_id = create_approval(thread_id, q)

            return {
                "question": q,
                "answer": "This request requires human approval before proceeding.",
                "status": "pending_approval",
                "approval_id": approval_id,
                "thought_process": ["HITL approval required."],
                "sources": [],
            }

        # Gate 3: Load persistent conversation history
        previous_messages = get_history(thread_id, memory_turns=6)

        messages = [
            {
                "role": row["role"],
                "content": row["content"],
            }
            for row in previous_messages
        ]

        messages.append(
            {
                "role": "user",
                "content": q,
            }
        )

        initial_state = {
            "messages": messages,
            "current_query": q,
            "documents": [],
            "plan": ["Start"],
            "status": "Initializing Graph...",
        }

        # Gate 4: Existing LangGraph RAG pipeline
        final_output = rag_agent.invoke(initial_state)

        answer = final_output.get("final_answer")

        if not answer:
            raise RuntimeError("RAG pipeline returned an empty answer.")

        # Persist both user question and assistant response
        save_turn(thread_id, q, answer)

        return {
            "question": q,
            "answer": answer,
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
            "thread_id": thread_id,
        }

    except HTTPException:
        raise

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


@app.get("/approvals")
def get_approvals(
    x_admin_key: str | None = Header(default=None),
):
    verify_admin(x_admin_key)

    approvals = list_approvals()

    return {
        "total": len(approvals),
        "approvals": approvals,
    }


@app.post("/approvals/{approval_id}/decision")
def approval_decision(
    approval_id: str,
    request: ApprovalDecisionRequest,
    x_admin_key: str | None = Header(default=None),
    x_admin_user: str = Header(default="admin"),
):
    verify_admin(x_admin_key)

    decision = request.decision.strip().lower()

    if decision not in ("approved", "rejected"):
        raise HTTPException(
            status_code=400,
            detail="Decision must be 'approved' or 'rejected'.",
        )

    try:
        result = decide_approval(
            approval_id=approval_id,
            decision=decision,
            actor=x_admin_user,
        )

    except Exception as exc:
        logfire.exception("Approval decision failed")

        if "invalid input syntax for type uuid" in str(exc).lower():
            raise HTTPException(
                status_code=400,
                detail="Invalid approval ID.",
            )

        raise HTTPException(
            status_code=500,
            detail="Could not update approval.",
        )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Approval not found or already decided.",
        )

    return {
        "message": f"Approval {decision}.",
        "approval": result,
    }
