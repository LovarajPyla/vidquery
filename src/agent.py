"""YouTube Agentic RAG agent.

Run from the project root:
    python -m src.agent

.env variables used by this project:
    GOOGLE_API_KEY=your_gemini_api_key
    TAVILY_API_KEY=your_tavily_api_key
"""

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from tavily import TavilyClient

from src.vector_store import search_video

load_dotenv()


class AgentResult(dict):
    """Dictionary result with convenient string/answer access."""

    def __str__(self) -> str:
        return str(self.get("answer", ""))

    @property
    def answer(self) -> str:
        return str(self.get("answer", ""))


def get_gemini_client():
    """Create Gemini client using this project's GOOGLE_API_KEY setting."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in your .env file.")
    return genai.Client(api_key=api_key)


def get_tavily_client():
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing in your .env file.")
    return TavilyClient(api_key=api_key)


def call_gemini(client, prompt: str, json_mode: bool = False) -> str:
    models = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_error = None

    for model_name in models:
        try:
            config = {"response_mime_type": "application/json"} if json_mode else None
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            output = getattr(response, "text", None)
            if not output:
                raise RuntimeError(f"Empty Gemini response from {model_name}.")
            return output.strip()
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        "Gemini API error. Tried models: " + ", ".join(models) +
        f". Last error: {last_error}"
    ) from last_error


def parse_json(raw_output: str) -> dict:
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*", "", raw_output,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    cleaned = re.sub(r"\s*```\s*$", "", cleaned, flags=re.MULTILINE).strip()

    if not cleaned.startswith("{"):
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start:end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from Gemini.")
    return data


def grade_context(question: str, video_context: str) -> dict:
    client = get_gemini_client()
    prompt = f"""You are a context-grading agent in an Agentic RAG system.
Determine whether the retrieved YouTube transcript excerpts directly answer
 the user's question.

Question:
{question}

Video transcript excerpts:
{video_context}

Rules:
- SUFFICIENT only when the excerpts contain the direct answer.
- INSUFFICIENT when important information is missing.
- Do not assume facts absent from the excerpts.
- If INSUFFICIENT, create a concise web search query.
- If SUFFICIENT, search_query must be an empty string.

Return only this JSON object:
{{
  "status": "SUFFICIENT or INSUFFICIENT",
  "reason": "short explanation",
  "search_query": "query or empty string"
}}"""

    try:
        try:
            raw = call_gemini(client, prompt, json_mode=True)
        except Exception:
            raw = call_gemini(client, prompt, json_mode=False)

        data = parse_json(raw)
        status_text = str(data.get("status", "")).upper()
        # Check INSUFFICIENT first because it contains the word SUFFICIENT.
        if "INSUFFICIENT" in status_text:
            status = "INSUFFICIENT"
        elif "SUFFICIENT" in status_text:
            status = "SUFFICIENT"
        else:
            status = "INSUFFICIENT"

        search_query = str(data.get("search_query", "")).strip()
        if status == "INSUFFICIENT" and not search_query:
            search_query = question

        return {
            "status": status,
            "reason": str(data.get("reason", "Evaluated by AI.")),
            "search_query": search_query if status == "INSUFFICIENT" else "",
        }
    except Exception as exc:
        return {
            "status": "INSUFFICIENT",
            "reason": f"Context grading failed; using web fallback. {exc}",
            "search_query": question,
        }


def format_context(items: Any) -> str:
    if items is None:
        return ""
    if isinstance(items, str):
        return items.strip()
    if isinstance(items, dict):
        for key in ("context", "text", "documents", "results"):
            if key in items:
                return format_context(items[key])
        return json.dumps(items, ensure_ascii=False, default=str)
    if isinstance(items, (list, tuple)):
        chunks = []
        for item in items:
            if isinstance(item, str):
                chunk = item
            elif isinstance(item, dict):
                chunk = item.get("page_content") or item.get("text") or item.get("content") or str(item)
                metadata = item.get("metadata") or {}
                timestamp = metadata.get("timestamp") or metadata.get("start")
                if timestamp is not None:
                    chunk = f"[Timestamp: {timestamp}] {chunk}"
            else:
                chunk = getattr(item, "page_content", None) or str(item)
            if chunk and str(chunk).strip():
                chunks.append(str(chunk).strip())
        return "\n\n".join(chunks)
    return str(items)


def retrieve_video_context(collection, question: str, k: int = 5) -> str:
    """Retrieve transcript chunks from the collection indexed by app.py.

    vector_store.search_video signature is:
        search_video(collection, query, top_k=3)
    """
    if collection is None:
        return ""

    # IMPORTANT: pass the collection first and use top_k (not k).
    results = search_video(collection, question, top_k=k)
    context = format_context(results)

    if context.strip().lower() in {
        "no video transcript available.",
        "no video transcript available",
    }:
        return ""

    return context


def search_web(query: str, max_results: int = 5) -> str:
    client = get_tavily_client()
    response = client.search(
        query=query,
        search_depth="advanced",
        max_results=max_results,
        include_answer=True,
    )

    sections = []
    if response.get("answer"):
        sections.append(f"Tavily summary:\n{response['answer']}")

    for index, result in enumerate(response.get("results", []), start=1):
        sections.append(
            f"[Web source {index}] {result.get('title', 'Untitled')}\n"
            f"URL: {result.get('url', '')}\n"
            f"{result.get('content', '')}"
        )

    return "\n\n".join(sections) or "No useful web results were found."


def generate_answer(question: str, video_context: str, web_context: str = "") -> str:
    client = get_gemini_client()
    prompt = f"""You are a helpful YouTube research assistant.

User question:
{question}

Video transcript excerpts:
{video_context or "No relevant transcript excerpts were retrieved."}

Web search results:
{web_context or "No web search was performed."}

Instructions:
- Prefer the video transcript when it directly answers the question.
- Use web results only to fill gaps or clarify missing information.
- Clearly distinguish information from the video and information from the web.
- Never invent facts, timestamps, code, or citations.
- If sources do not answer the question, explain what is missing.
- Explain technical topics clearly, using steps or code where useful.
- If you use web results, include their URLs in a short Sources section.
"""
    return call_gemini(client, prompt)


def run_agent(question: str, collection, k: int = 5) -> AgentResult:
    """Run retrieval -> grading -> optional web search -> answer generation.

    Call from Streamlit as: run_agent(user_query, st.session_state.collection, k=5)
    """
    question = question.strip()
    if not question:
        raise ValueError("Please provide a question.")
    if collection is None:
        raise ValueError("No video collection is loaded. Load a YouTube video first.")

    # 1. Retrieve from the exact collection created by index_video_chunks().
    video_context = retrieve_video_context(collection, question, k=k)

    # 2. Grade retrieved transcript context.
    if video_context:
        grade = grade_context(question, video_context)
    else:
        grade = {
            "status": "INSUFFICIENT",
            "reason": "No relevant transcript excerpts were returned by the vector store.",
            "search_query": question,
        }

    # 3. Search the web only when transcript context is insufficient.
    web_context = ""
    if grade["status"] == "INSUFFICIENT":
        try:
            web_context = search_web(grade.get("search_query") or question)
        except Exception as exc:
            web_context = f"Web search failed: {exc}"

    # 4. Generate the final response using both available sources.
    answer = generate_answer(question, video_context, web_context)

    return AgentResult(
        answer=answer,
        grade=grade,
        video_context=video_context,
        web_context=web_context,
    )


if __name__ == "__main__":
    print("\nYouTube Agentic RAG")
    print("-" * 50)
    print("This module needs an indexed Chroma collection from the Streamlit app.")
    print("Run the app with: streamlit run app.py")
