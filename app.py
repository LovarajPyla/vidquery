"""Streamlit UI for the YouTube Agentic RAG application."""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# --------------------------------------------------
# 1. PROJECT CONFIGURATION AND ENVIRONMENT
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Load the project's .env file before importing modules that use API keys.
load_dotenv(BASE_DIR / ".env", override=True)

# Support either key name, while keeping both names consistent for libraries
# that look for GOOGLE_API_KEY or GEMINI_API_KEY.
gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key
    os.environ["GOOGLE_API_KEY"] = gemini_key

from src.transcriber import extract_video_id, get_chunked_transcript
from src.vector_store import index_video_chunks
from src.agent import run_agent


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube Agentic RAG",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 YouTube Agentic RAG")
st.caption(
    "Ask questions about YouTube videos using Retrieval-Augmented Generation "
    "and AI agents. Gemini generates answers, while Tavily supplies external "
    "information when the transcript does not contain enough context."
)


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

DEFAULTS = {
    "collection": None,
    "current_url": "",
    "video_id": None,
    "chunks_count": 0,
    "messages": [],
    "indexing_complete": False,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_video():
    """Clear the active video and its chat history."""
    st.session_state.collection = None
    st.session_state.current_url = ""
    st.session_state.video_id = None
    st.session_state.chunks_count = 0
    st.session_state.messages = []
    st.session_state.indexing_complete = False


def clear_chat():
    st.session_state.messages = []


def render_agent_details(message):
    """Render optional execution metadata saved with an assistant message."""
    grade = message.get("grade") or {}
    if grade or message.get("video_context") or message.get("web_context"):
        with st.expander("Agent execution details"):
            if grade:
                st.write("**Context status:**", grade.get("status", "Unknown"))
                st.write("**Grading reason:**", grade.get("reason", ""))
                if grade.get("search_query"):
                    st.write("**Web search query:**", grade["search_query"])
            if message.get("video_context"):
                st.markdown("**Retrieved video transcript**")
                st.text(message["video_context"])
            if message.get("web_context"):
                st.markdown("**Web search context**")
                st.text(message["web_context"])


# --------------------------------------------------
# 4. SIDEBAR: VIDEO LOADING AND STATUS
# --------------------------------------------------

with st.sidebar:
    st.header("📽️ Load YouTube Video")

    video_url = st.text_input(
        "Enter Video URL:",
        value=st.session_state.current_url,
        # placeholder="https://www.youtube.com/watch?v=VIDEO_ID",
        # key="video_url_input",
    )

    load_clicked = st.button(
        "Load Video",
        type="primary",
        use_container_width=True,
    )

    if load_clicked:
        cleaned_url = video_url.strip()

        if not cleaned_url:
            st.warning("Please enter a YouTube video URL.")
        else:
            try:
                with st.spinner("Extracting transcript and indexing video..."):
                    video_id = extract_video_id(cleaned_url)
                    chunks = get_chunked_transcript(cleaned_url)

                    if not chunks:
                        raise ValueError("No transcript chunks were found.")

                    # index_video_chunks returns the Chroma collection object.
                    collection = index_video_chunks(chunks)
                    if collection is None:
                        raise RuntimeError("Vector database indexing returned no collection.")

                    # Update state only after extraction and indexing succeed.
                    st.session_state.collection = collection
                    st.session_state.current_url = cleaned_url
                    st.session_state.video_id = video_id
                    st.session_state.chunks_count = len(chunks)
                    st.session_state.messages = []
                    st.session_state.indexing_complete = True

                st.success(f"Successfully indexed {len(chunks)} transcript chunks.")
                st.rerun()

            except Exception as exc:
                st.error(f"Video loading error: {exc}")

    if st.session_state.indexing_complete and st.session_state.video_id:
        st.divider()
        st.subheader("🎬 Current Video")
        st.iframe(
            f"https://www.youtube.com/embed/{st.session_state.video_id}",
            height=180,
        )
        st.metric("Transcript Chunks Indexed", st.session_state.chunks_count)
        st.success("Video indexed successfully!")

        if st.button("🗑️ Clear Video", use_container_width=True):
            clear_video()
            st.rerun()

    st.divider()
    st.subheader("🔌 API Configuration")

    # This checks whether a key exists; it does not make a live API request.
    st.write(
        "Gemini API:",
        "🟢 Key found" if gemini_key else "🔴 Key missing",
    )
    tavily_key = os.getenv("TAVILY_API_KEY")
    st.write(
        "Tavily API:",
        "🟢 Key found" if tavily_key else "🔴 Key missing",
    )

    st.caption("Key presence is shown here; authentication is verified when an API is called.")

    if st.button("🧹 Clear Chat", use_container_width=True):
        clear_chat()
        st.rerun()


# --------------------------------------------------
# 5. VIDEO STATUS
# --------------------------------------------------

if st.session_state.indexing_complete:
    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("Transcript Chunks", st.session_state.chunks_count)
    with metric_col2:
        st.metric("Video Status", "Indexed")


# --------------------------------------------------
# 6. CHAT INTERFACE
# --------------------------------------------------

if st.session_state.collection is None:
    st.info("👈 Enter a YouTube video URL in the sidebar and click **Load Video** to get started.")
else:
    st.subheader("💬 Ask Questions")

    # Restore the conversation on Streamlit reruns.
    for saved_message in st.session_state.messages:
        with st.chat_message(saved_message["role"]):
            st.markdown(saved_message["content"])
            if saved_message["role"] == "assistant":
                render_agent_details(saved_message)

    user_query = st.chat_input("Ask anything about this video...")

    if user_query:
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
        })

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("🤖 Retrieving context and generating an answer..."):
                try:
                    # IMPORTANT: actual agent signature is:
                    # run_agent(question, collection, k=5)
                    # vector_store.search_video signature is:
                    # search_video(collection, query, top_k=...)
                    result = run_agent(
                        user_query,
                        st.session_state.collection,
                        k=5,
                    )

                    answer = result.get("answer", "No answer was generated.")
                    grade = result.get("grade", {})
                    video_context = result.get("video_context", "")
                    web_context = result.get("web_context", "")

                    assistant_message = {
                        "role": "assistant",
                        "content": answer,
                        "grade": grade,
                        "video_context": video_context,
                        "web_context": web_context,
                    }

                    st.markdown(answer)
                    render_agent_details(assistant_message)
                    st.session_state.messages.append(assistant_message)

                except Exception as exc:
                    error_message = f"Error generating response: {exc}"
                    st.error(error_message)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                    })
