import hmac
import os
import re
import uuid
from typing import Optional

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

from app.agents.graph import rag_agent
from app.db import (
    initialize_database,
    get_history,
    save_turn,
    create_conversation,
    update_conversation_title,
    list_conversations,
    create_approval,
    list_approvals,
    decide_approval,
)
from app.guardrails import initialize_rails, guard


app = FastAPI(title="Enterprise Agentic RAG API")


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = None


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

    if not x_admin_key or not hmac.compare_digest(x_admin_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing admin API key.",
        )


def validate_thread_id(thread_id: str):
    try:
        return str(uuid.UUID(thread_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="thread_id must be a valid UUID.",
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
        "conversation_management": "enabled",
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
        return Response(content=png_bytes, media_type="image/png")
    except Exception:
        logfire.exception("Graph visualization failed")
        return JSONResponse(
            status_code=500,
            content={"error": "Could not generate graph image."},
        )


# --------------------------------------------------
# CONVERSATION LIST
# --------------------------------------------------


@app.get("/conversations")
def get_conversations():
    tenant_id = os.getenv("TENANT_ID")

    if not tenant_id:
        raise HTTPException(
            status_code=503,
            detail="TENANT_ID is missing from environment.",
        )

    conversations = list_conversations(tenant_id)

    return {
        "total": len(conversations),
        "conversations": [
            {
                "thread_id": str(item["thread_id"]),
                "title": item["title"],
                "message_count": item["message_count"],
                "created_at": item["created_at"].isoformat(),
                "updated_at": item["updated_at"].isoformat(),
            }
            for item in conversations
        ],
    }


# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------


@app.get("/conversations/{thread_id}/messages")
def get_conversation_messages(thread_id: str):
    tenant_id = os.getenv("TENANT_ID")

    if not tenant_id:
        raise HTTPException(
            status_code=503,
            detail="TENANT_ID is missing from environment.",
        )

    thread_id = validate_thread_id(thread_id)

    messages = get_history(
        tenant_id,
        thread_id,
        memory_turns=100,
    )

    return {
        "thread_id": thread_id,
        "total": len(messages),
        "messages": messages,
    }


# --------------------------------------------------
# RAG QUERY + MEMORY + HITL
# --------------------------------------------------


@app.post("/query")
def query(request: QueryRequest):
    q = request.q.strip()

    if not q:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    tenant_id = os.getenv("TENANT_ID")

    if not tenant_id:
        raise HTTPException(
            status_code=503,
            detail="TENANT_ID is missing from environment.",
        )

    thread_id = (
        validate_thread_id(request.thread_id)
        if request.thread_id
        else str(uuid.uuid4())
    )

    try:
        # Register conversation and title.
        create_conversation(
            tenant_id,
            thread_id,
            q[:100],
        )

        # Guardrails
        rail_fired, rail_response = guard(q)

        if rail_fired:
            return {
                "question": q,
                "answer": sanitize_rail_response(rail_response),
                "thought_process": [
                    "Intent: Guardrails Fired",
                    "Retrieval: Skipped",
                ],
                "status": "Blocked by guardrails.",
                "sources": [],
                "thread_id": thread_id,
            }

        # HITL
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
                "answer": ("This request requires human approval before proceeding."),
                "status": "pending_approval",
                "approval_id": approval_id,
                "thought_process": ["HITL approval required."],
                "sources": [],
                "thread_id": thread_id,
            }

        # Load PostgreSQL history
        previous_messages = get_history(
            tenant_id,
            thread_id,
            memory_turns=6,
        )

        messages = [
            {"role": row["role"], "content": row["content"]}
            for row in previous_messages
        ]

        messages.append({"role": "user", "content": q})

        initial_state = {
            "messages": messages,
            "current_query": q,
            "documents": [],
            "plan": ["Start"],
            "status": "Initializing Graph...",
        }

        final_output = rag_agent.invoke(initial_state)

        answer = final_output.get("final_answer")

        if not answer:
            raise RuntimeError("RAG pipeline returned an empty answer.")

        # Save first question as title; keep existing title unchanged.
        save_turn(tenant_id, thread_id, q, answer)

        logfire.info(
            "Conversation persisted",
            thread_id=thread_id,
        )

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
                    "I encountered an internal error while "
                    "processing your request. Please try again."
                ),
                "thought_process": ["Error encountered during execution."],
                "status": "error",
                "sources": [],
                "thread_id": thread_id,
            },
        )


# --------------------------------------------------
# HITL
# --------------------------------------------------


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
    except Exception:
        logfire.exception("Approval decision failed")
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
