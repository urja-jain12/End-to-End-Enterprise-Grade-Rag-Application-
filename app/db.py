import json
import uuid
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from app.config import settings


@contextmanager
def connection():
    database_url = os.getenv("DATABASE_URL") or settings.DATABASE_URL

    if not database_url:
        raise RuntimeError("DATABASE_URL is missing from .env")

    with psycopg.connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=10,
    ) as conn:
        yield conn


def initialize_database():
    with connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
            ON chat_messages (conversation_id, id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                id UUID PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected')),
                decision_by TEXT,
                decision_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_events (
                id BIGSERIAL PRIMARY KEY,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                detail JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)


def get_history(conversation_id: str, memory_turns: int = 6):
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM (
                SELECT id, role, content
                FROM chat_messages
                WHERE conversation_id = %s
                ORDER BY id DESC
                LIMIT %s
            ) recent
            ORDER BY id ASC
            """,
            (conversation_id, memory_turns * 2),
        ).fetchall()

    return rows


def save_turn(conversation_id: str, question: str, answer: str):
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (conversation_id, role, content)
            VALUES (%s, 'user', %s), (%s, 'assistant', %s)
            """,
            (conversation_id, question, conversation_id, answer),
        )


def create_approval(conversation_id: str, question: str) -> str:
    approval_id = uuid.uuid4()

    with connection() as conn:
        conn.execute(
            """
            INSERT INTO approvals (id, conversation_id, question)
            VALUES (%s, %s, %s)
            """,
            (approval_id, conversation_id, question),
        )

        conn.execute(
            """
            INSERT INTO audit_events (actor, action, detail)
            VALUES (%s, %s, %s::jsonb)
            """,
            (
                conversation_id,
                "approval_requested",
                json.dumps({"approval_id": str(approval_id)}),
            ),
        )

    return str(approval_id)


def list_approvals():
    with connection() as conn:
        return conn.execute(
            """
            SELECT id, conversation_id, question, status,
                   decision_by, decision_at, created_at
            FROM approvals
            ORDER BY created_at DESC
        """
        ).fetchall()


def decide_approval(approval_id: str, decision: str, actor: str):
    with connection() as conn:
        approval = conn.execute(
            """
            UPDATE approvals
            SET status = %s,
                decision_by = %s,
                decision_at = NOW()
            WHERE id = %s AND status = 'pending'
            RETURNING id, conversation_id, question, status,
                      decision_by, decision_at, created_at
            """,
            (decision, actor, approval_id),
        ).fetchone()

        if approval is None:
            return None

        conn.execute(
            """
            INSERT INTO audit_events (actor, action, detail)
            VALUES (%s, %s, %s::jsonb)
            """,
            (
                actor,
                f"approval_{decision}",
                json.dumps({"approval_id": approval_id}),
            ),
        )

    return approval
