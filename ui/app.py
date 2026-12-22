
import os
import time
import uuid

import logfire
import requests
import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
load_dotenv(os.path.join(ROOT_DIR, ".env"))

BACKEND_URL = os.getenv(
    "BACKEND_URL", "http://127.0.0.1:8000"
).rstrip("/")

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

try:
    logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))
    LOGFIRE_STATUS = "Connected & Tracing"
except Exception as e:
    LOGFIRE_STATUS = f"Standby: {e}"


st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "loaded_thread" not in st.session_state:
    st.session_state.loaded_thread = None

if "conversations" not in st.session_state:
    st.session_state.conversations = []

if "approvals" not in st.session_state:
    st.session_state.approvals = []


# --------------------------------------------------
# API HELPERS
# --------------------------------------------------

def admin_headers():
    headers = {}

    if ADMIN_API_KEY:
        headers["X-Admin-Key"] = ADMIN_API_KEY

    return headers


def fetch_conversations():
    try:
        response = requests.get(
            f"{BACKEND_URL}/conversations",
            timeout=20,
        )
        response.raise_for_status()
        return response.json().get("conversations", [])
    except requests.RequestException as e:
        st.error(f"Could not load conversations: {e}")
        return []


def fetch_messages(thread_id):
    try:
        response = requests.get(
            f"{BACKEND_URL}/conversations/{thread_id}/messages",
            timeout=20,
        )
        response.raise_for_status()
        return response.json().get("messages", [])
    except requests.RequestException as e:
        st.error(f"Could not load conversation: {e}")
        return []


def fetch_approvals():
    try:
        response = requests.get(
            f"{BACKEND_URL}/approvals",
            headers=admin_headers(),
            timeout=20,
        )
        response.raise_for_status()
        return response.json().get("approvals", [])
    except requests.RequestException as e:
        st.error(f"Could not load approvals: {e}")
        return []


def make_decision(approval_id, decision):
    try:
        response = requests.post(
            f"{BACKEND_URL}/approvals/{approval_id}/decision",
            json={"decision": decision},
            headers={
                **admin_headers(),
                "X-Admin-User": "admin",
            },
            timeout=20,
        )
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as e:
        return False, str(e)


# --------------------------------------------------
# LOAD CONVERSATIONS
# --------------------------------------------------

st.session_state.conversations = fetch_conversations()

if st.session_state.loaded_thread != st.session_state.thread_id:
    st.session_state.messages = fetch_messages(
        st.session_state.thread_id
    )
    st.session_state.loaded_thread = st.session_state.thread_id


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🧠 Agent OS")
    st.divider()

    st.success(f"Logfire: {LOGFIRE_STATUS}")

    if st.button(
        "➕ New Chat",
        use_container_width=True,
        type="primary",
    ):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.loaded_thread = st.session_state.thread_id
        st.rerun()

    st.divider()

    st.subheader("💬 Recent Conversations")

    if not st.session_state.conversations:
        st.caption("No saved conversations yet.")

    for conversation in st.session_state.conversations:

        conversation_id = str(conversation["thread_id"])
        title = conversation.get("title") or "Untitled conversation"

        if st.button(
            f"💬 {title}",
            key=f"conversation_{conversation_id}",
            use_container_width=True,
            type=(
                "primary"
                if conversation_id == st.session_state.thread_id
                else "secondary"
            ),
        ):
            st.session_state.thread_id = conversation_id
            st.session_state.loaded_thread = None
            st.rerun()

    st.divider()

    st.subheader("🗄️ Persistent Memory")

    if st.button(
        "🔄 Refresh Memory",
        use_container_width=True,
    ):
        st.session_state.conversations = fetch_conversations()
        st.session_state.loaded_thread = None
        st.rerun()

    st.metric(
        "Stored Conversations",
        len(st.session_state.conversations),
    )

    st.metric(
        "Messages in Current Chat",
        len(st.session_state.messages),
    )

    with st.expander("View Current Conversation Memory"):

        if st.session_state.messages:
            for index, message in enumerate(
                st.session_state.messages,
                start=1,
            ):
                st.markdown(
                    f"**{index}. {message['role'].upper()}**"
                )
                st.write(message["content"])
                st.divider()
        else:
            st.info("No messages in this conversation yet.")

    st.divider()

    st.subheader("🛡️ Human-in-the-Loop")

    if not ADMIN_API_KEY:
        st.warning("ADMIN_API_KEY missing from .env")

    if st.button(
        "📋 Refresh Approvals",
        use_container_width=True,
    ):
        st.session_state.approvals = fetch_approvals()

    pending = [
        approval
        for approval in st.session_state.approvals
        if approval.get("status") == "pending"
    ]

    st.metric("Pending Approvals", len(pending))

    for approval in pending:

        approval_id = str(approval["id"])

        with st.expander(
            f"Approval {approval_id[:8]}"
        ):
            st.write(approval.get("question", ""))

            col1, col2 = st.columns(2)

            with col1:
                if st.button(
                    "✅ Approve",
                    key=f"approve_{approval_id}",
                    use_container_width=True,
                ):
                    success, result = make_decision(
                        approval_id,
                        "approved",
                    )

                    if success:
                        st.success("Approval recorded.")
                        st.session_state.approvals = fetch_approvals()
                        st.rerun()
                    else:
                        st.error(str(result))

            with col2:
                if st.button(
                    "❌ Reject",
                    key=f"reject_{approval_id}",
                    use_container_width=True,
                ):
                    success, result = make_decision(
                        approval_id,
                        "rejected",
                    )

                    if success:
                        st.success("Request rejected.")
                        st.session_state.approvals = fetch_approvals()
                        st.rerun()
                    else:
                        st.error(str(result))

    st.divider()

    if st.button(
        "🗑️ Clear Current Chat View",
        use_container_width=True,
    ):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.loaded_thread = st.session_state.thread_id
        st.rerun()


# --------------------------------------------------
# MAIN CHAT
# --------------------------------------------------

st.title("🤖 Enterprise Agentic Assistant")

st.caption(
    "Production RAG • LangGraph • PostgreSQL Memory • HITL"
)

st.divider()

# Display saved messages
for message in st.session_state.messages:

    avatar = (
        AI_AVATAR
        if message["role"] == "assistant"
        else USER_AVATAR
    )

    with st.chat_message(
        message["role"],
        avatar=avatar,
    ):
        st.markdown(message["content"])


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

if prompt := st.chat_input("Ask about your documentation..."):

    with logfire.span(
        "User Chat Interaction",
        user_query=prompt,
    ):

        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):

            with st.status(
                "🔍 Agent is thinking...",
                expanded=True,
            ) as status:

                try:
                    response = requests.post(
                        f"{BACKEND_URL}/query",
                        json={
                            "q": prompt,
                            "thread_id": st.session_state.thread_id,
                        },
                        timeout=120,
                    )

                    response.raise_for_status()
                    data = response.json()

                    for step in data.get("thought_process") or []:
                        st.write(f"⚙️ {step}")

                    status.update(
                        label="✅ Processing complete",
                        state="complete",
                        expanded=False,
                    )

                except requests.RequestException as e:
                    status.update(
                        label="❌ Backend request failed",
                        state="error",
                    )
                    st.error(str(e))
                    st.stop()

            answer = data.get("answer", "No response received.")

            placeholder = st.empty()
            displayed = ""

            for character in answer:
                displayed += character
                placeholder.markdown(displayed + "▌")
                time.sleep(0.002)

            placeholder.markdown(answer)

            if data.get("status") == "pending_approval":
                st.warning(
                    "🛡️ This request requires human approval."
                )
                st.info(
                    f"Approval ID: {data.get('approval_id')}"
                )

            else:
                sources = data.get("sources") or []

                if sources:
                    with st.expander("📄 Retrieved Sources"):
                        for index, source in enumerate(
                            sources,
                            start=1,
                        ):
                            st.markdown(f"**Chunk {index}**")
                            st.info(source)

            logfire.info("Chat cycle completed.")

    # Reload saved history and conversation list from PostgreSQL.
    st.session_state.messages = fetch_messages(
        st.session_state.thread_id
    )

    st.session_state.loaded_thread = st.session_state.thread_id
    st.session_state.conversations = fetch_conversations()
    st.rerun()
