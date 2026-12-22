import json
import os
import uuid
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

load_dotenv()


@contextmanager
def connection():
    database_url = os.getenv("DATABASE_URL")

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
        # 1. Conversations table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                tenant_id TEXT NOT NULL,
                thread_id UUID NOT NULL,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (tenant_id, thread_id)
            )
        """)

        # 2. Existing messages table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                conversation_id UUID NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
            ON chat_messages (tenant_id, conversation_id, id)
        """)

        # 3. Conversation listing index
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
            ON conversations (tenant_id, updated_at DESC)
        """)

        # 4. Approvals
        conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                id UUID PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN ('pending', 'approved', 'rejected')
                    ),
                decision_by TEXT,
                decision_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        # 5. Audit log
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_events (
                id BIGSERIAL PRIMARY KEY,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                detail JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

    with connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                conversation_id UUID NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
            ON chat_messages (tenant_id, conversation_id, id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                id UUID PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN (
                            'pending',
                            'approved',
                            'rejected'
                        )
                    ),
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


def get_history(
    tenant_id: str,
    conversation_id: uuid.UUID,
    memory_turns: int = 6,
):
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM (
                SELECT id, role, content
                FROM chat_messages
                WHERE tenant_id = %s
                  AND conversation_id = %s
                ORDER BY id DESC
                LIMIT %s
            ) recent
            ORDER BY id ASC
            """,
            (
                tenant_id,
                conversation_id,
                memory_turns * 2,
            ),
        ).fetchall()

    return rows


def save_turn(
    tenant_id: str,
    conversation_id: uuid.UUID,
    question: str,
    answer: str,
):
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (
                tenant_id,
                conversation_id,
                role,
                content
            )
            VALUES
                (%s, %s, 'user', %s),
                (%s, %s, 'assistant', %s)
            """,
            (
                tenant_id,
                conversation_id,
                question,
                tenant_id,
                conversation_id,
                answer,
            ),
        )


def create_approval(conversation_id: str, question: str) -> str:
    approval_id = uuid.uuid4()

    with connection() as conn:
        conn.execute(
            """
            INSERT INTO approvals (
                id,
                conversation_id,
                question
            )
            VALUES (%s, %s, %s)
            """,
            (
                approval_id,
                str(conversation_id),
                question,
            ),
        )

        conn.execute(
            """
            INSERT INTO audit_events (
                actor,
                action,
                detail
            )
            VALUES (%s, %s, %s::jsonb)
            """,
            (
                str(conversation_id),
                "approval_requested",
                json.dumps({"approval_id": str(approval_id)}),
            ),
        )

    return str(approval_id)


def list_approvals():
    with connection() as conn:
        return conn.execute(
            """
            SELECT
                id,
                conversation_id,
                question,
                status,
                decision_by,
                decision_at,
                created_at
            FROM approvals
            ORDER BY created_at DESC
            """
        ).fetchall()


def decide_approval(approval_id: str, decision: str, actor: str):
    with connection() as conn:
        approval = conn.execute(
            """
            UPDATE approvals
            SET
                status = %s,
                decision_by = %s,
                decision_at = NOW()
            WHERE
                id = %s
                AND status = 'pending'
            RETURNING
                id,
                conversation_id,
                question,
                status,
                decision_by,
                decision_at,
                created_at
            """,
            (
                decision,
                actor,
                approval_id,
            ),
        ).fetchone()

        if approval is None:
            return None

        conn.execute(
            """
            INSERT INTO audit_events (
                actor,
                action,
                detail
            )
            VALUES (%s, %s, %s::jsonb)
            """,
            (
                actor,
                f"approval_{decision}",
                json.dumps({"approval_id": approval_id}),
            ),
        )

    return approval


def create_conversation(
    tenant_id: str,
    thread_id,
    title: str = "New conversation",
):
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations (
                tenant_id, thread_id, title
            )
            VALUES (%s, %s, %s)
            ON CONFLICT (tenant_id, thread_id) DO NOTHING
            """,
            (tenant_id, thread_id, title[:100]),
        )


def update_conversation_title(
    tenant_id: str,
    thread_id,
    title: str,
):
    with connection() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = %s, updated_at = NOW()
            WHERE tenant_id = %s AND thread_id = %s
            """,
            (title.strip()[:100], tenant_id, thread_id),
        )


def list_conversations(tenant_id: str):
    with connection() as conn:
        return conn.execute(
            """
            SELECT
                c.thread_id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN chat_messages m
                ON m.tenant_id = c.tenant_id
                AND m.conversation_id = c.thread_id
            WHERE c.tenant_id = %s
            GROUP BY
                c.tenant_id,
                c.thread_id,
                c.title,
                c.created_at,
                c.updated_at
            ORDER BY c.updated_at DESC
            """,
            (tenant_id,),
        ).fetchall()
