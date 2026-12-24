# VidQuery --- Agentic YouTube RAG

> Ask questions about a YouTube video, retrieve relevant transcript
> passages, and use web search when the transcript does not contain
> enough information.

**VidQuery — Agentic YouTube RAG** is a Streamlit-based, transcript-grounded RAG application.
It combines YouTube caption retrieval, semantic search with Sentence
Transformers and ChromaDB, Gemini-based context evaluation and answer
generation, and conditional external search through Tavily.

**Current scope:** VidQuery processes the text available in YouTube
captions/transcripts. It does not currently download or transcribe raw
audio, extract video frames, or perform visual/image understanding.

------------------------------------------------------------------------

## Features

-   Accepts standard YouTube video, Shorts, `youtu.be`, embed, and live
    URL formats.
-   Retrieves available YouTube captions using `youtube-transcript-api`.
-   Groups caption segments into approximately 60-second, timestamped
    transcript chunks.
-   Generates 384-dimensional text embeddings with
    `sentence-transformers/all-MiniLM-L6-v2`.
-   Stores transcript text, embeddings, and timestamp metadata in
    ChromaDB.
-   Retrieves semantically relevant transcript chunks for a user's
    question.
-   Uses Gemini to evaluate whether the retrieved transcript is
    sufficient.
-   Calls Tavily conditionally when the transcript context is
    insufficient.
-   Uses Gemini to generate a final response from the retrieved
    transcript and any available web context.
-   Displays the answer, chat history, video player, chunk count, and
    agent execution details in Streamlit.

## Architecture

``` text
                  YouTube URL
                       |
                       v
             src/transcriber.py
          Extract video ID and captions
                       |
                       v
             Time-based chunking
              (~60-second windows)
                       |
                       v
             src/vector_store.py
        Sentence Transformers embeddings
              all-MiniLM-L6-v2
                       |
                       v
                    ChromaDB
        Transcript + embedding + timestamp
                       |
                       v
                 User question
                       |
                       v
                src/agent.py
                       |
             Semantic retrieval
                       |
                       v
             Gemini context grading
                       |
                Is context enough?
                 /           \
               Yes            No
                |              |
                |        Tavily web search
                |              |
                +------+-------+
                       |
                       v
             Gemini answer generation
                       |
                       v
                 Streamlit UI
```

### Main components

  -----------------------------------------------------------------------
  Component               File                    Responsibility
  ----------------------- ----------------------- -----------------------
  User interface          `app.py`                Loads videos, manages
                                                  Streamlit session state
                                                  and chat, calls the
                                                  agent, and displays
                                                  results.

  Transcript extraction   `src/transcriber.py`    Extracts a YouTube
                                                  video ID, fetches
                                                  available captions,
                                                  normalizes caption
                                                  entries, and groups
                                                  them into timestamped
                                                  chunks.

  Embeddings and vector   `src/vector_store.py`   Creates text
  store                                           embeddings, indexes
                                                  chunks in ChromaDB, and
                                                  retrieves relevant
                                                  chunks by semantic
                                                  similarity.

  Agent orchestration     `src/agent.py`          Coordinates retrieval,
                                                  Gemini context grading,
                                                  conditional Tavily
                                                  search, and final
                                                  Gemini response
                                                  generation.
  -----------------------------------------------------------------------

## How it works

### 1. Video loading and transcript extraction

When a YouTube URL is submitted, `app.py` calls:

``` python
video_id = extract_video_id(video_url)
chunks = get_chunked_transcript(video_url)
```

`transcriber.py` supports common YouTube URL formats and retrieves
available captions, preferring English (`en`, `en-US`, `en-GB`) and
falling back to another available transcript when possible.

Each caption entry is normalized into text and a start time. The
transcript API provides caption text; this project does not download or
analyze the video's raw audio.

### 2. Time-based transcript chunking

The transcriber groups caption entries into approximately 60-second
windows. Each chunk has this structure:

``` python
{
    "chunk_id": "chunk_0",
    "timestamp": "00:00",
    "text": "Combined caption text for this time window..."
}
```

The chunk boundary is based on the start time of the first caption in
the current chunk. It is therefore an approximate time-window strategy,
not a strict token-count or sentence-aware splitter. The current
implementation does not add overlap between adjacent chunks.

You can change the window size when calling the function:

``` python
chunks = get_chunked_transcript(
    video_url,
    window_seconds=60
)
```

### 3. Embedding generation and indexing

`vector_store.py` loads `all-MiniLM-L6-v2` through Sentence
Transformers. It converts each chunk's text into a 384-dimensional
embedding.

ChromaDB stores: - The original transcript text. - The embedding
vector. - The chunk ID. - The chunk's starting timestamp as metadata.

The collection is named `youtube_video_rag`. The current implementation
deletes and recreates this collection whenever a new video is indexed.

### 4. Semantic retrieval

When a question is submitted, the same embedding model converts the
question into a vector. ChromaDB compares it with the stored transcript
embeddings and returns the closest matching chunks.

The agent calls:

``` python
search_video(collection, question, top_k=5)
```

The actual number returned cannot exceed the number of chunks stored in
the collection. Retrieved passages are formatted with their timestamps
before being sent to Gemini.

### 5. Gemini context evaluation

The agent sends the question and retrieved transcript passages to
Gemini. Gemini is prompted to return a structured decision:

-   `SUFFICIENT`: the retrieved transcript directly contains enough
    information.
-   `INSUFFICIENT`: important information is missing, and a web search
    query should be generated.

This is an LLM-based assessment based on the prompt; it is not a
deterministic relevance score.

### 6. Conditional Tavily web search

If the context is insufficient, the agent sends the generated search
query to Tavily. Tavily returns an optional summary and relevant search
results containing titles, URLs, and extracted webpage content.

Tavily is used for external web information. It does not retrieve
YouTube captions, process audio, analyze video frames, or generate the
final response.

If Tavily fails, the agent records the web-search error and continues to
final answer generation with the available context.

### 7. Final answer generation

Gemini receives: - The user's original question. - Retrieved video
transcript passages. - Tavily results, if a web search was performed.

The prompt instructs Gemini to prioritize the video transcript, use web
results to fill gaps, distinguish video-derived information from
web-derived information, and avoid inventing facts or timestamps.

The agent returns the answer and execution details to Streamlit.

## Technology stack

  -----------------------------------------------------------------------
  Technology                          Usage
  ----------------------------------- -----------------------------------
  Python                              Application logic

  Streamlit                           Web interface and chat

  YouTube Transcript API              Retrieves available captions

  Sentence Transformers               Text embedding generation

  `all-MiniLM-L6-v2`                  384-dimensional sentence embeddings

  ChromaDB                            Vector storage and similarity
                                      retrieval

  Google Gemini API (`google-genai`)  Context grading and final answer
                                      generation

  Tavily API                          Conditional external web search

  python-dotenv                       Environment variable loading
  -----------------------------------------------------------------------

## Project structure

``` text
VidQuery/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── src/
    ├── __init__.py
    ├── agent.py
    ├── transcriber.py
    └── vector_store.py
```

## Getting started

### Prerequisites

-   Python 3.10 or newer (use a Python version supported by the
    installed dependencies).
-   A Google AI Studio API key with access to a Gemini model configured
    in `src/agent.py`.
-   A Tavily API key for conditional web search.
-   Internet access to retrieve YouTube captions and call the APIs.

### 1. Clone the repository

``` bash
git clone https://github.com/<your-username>/vidquery.git
cd vidquery
```

### 2. Create and activate a virtual environment

macOS / Linux:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root:

``` env
GOOGLE_API_KEY=your_google_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

The current `app.py` supports either `GOOGLE_API_KEY` or
`GEMINI_API_KEY` for Gemini and normalizes the value for the agent. The
agent itself reads `GOOGLE_API_KEY`.

Do not commit `.env` or paste API keys into source code, screenshots,
issues, or public repositories. Use `.env.example` as a template with
placeholder values only.

### 5. Run the application

From the project root:

``` bash
streamlit run app.py
```

Streamlit will print a local URL, usually:

``` text
http://localhost:8501
```

### 6. Use the application

1.  Open the Streamlit URL.
2.  Paste a YouTube video URL into the sidebar.
3.  Select **Load Video**.
4.  Wait for captions to be fetched, chunked, embedded, and indexed.
5.  Enter a question in the chat input.
6.  Read the answer and expand **Agent execution details** to inspect
    the context grade, retrieved transcript, and web context.

## Configuration

### Transcript chunk duration

The default chunk window is 60 seconds. Change the `window_seconds`
argument in the call to `get_chunked_transcript()` in `app.py` to use a
different window.

### Retrieval count

The Streamlit application currently calls:

``` python
run_agent(
    user_query,
    st.session_state.collection,
    k=5
)
```

Change `k` to adjust the maximum number of transcript chunks retrieved
for each question.

### Gemini models

The Gemini model identifiers are configured in `src/agent.py` in the
`call_gemini()` function. Model availability depends on the Google AI
API account and current model lifecycle. Update these identifiers when
required by the provider.

## Current limitations

-   **Caption-dependent:** The application relies on captions accessible
    through YouTube Transcript API. It does not run speech recognition
    on raw audio.
-   **No visual understanding:** It does not download video frames,
    inspect slides, read on-screen code, or analyze images.
-   **Text-only retrieval:** Embeddings and ChromaDB indexing are based
    on transcript text, not video images.
-   **Approximate time chunking:** Chunks use caption start times and
    have no overlap or token-aware splitting.
-   **Single active collection:** The fixed collection is deleted and
    recreated when a new video is indexed.
-   **In-memory ChromaDB client:** The current `chromadb.Client()`
    configuration is not set up for persistent storage across
    application restarts.
-   **LLM-based context grading:** Gemini's sufficient/insufficient
    decision depends on the prompt and model output.
-   **External search dependency:** Tavily search requires a valid API
    key and network access.
-   **No guaranteed source verification:** The final answer is generated
    from retrieved text and model reasoning; users should verify
    important claims against the original video and cited web sources.

## Potential future improvements

-   Add Whisper or another ASR model as a fallback when captions are
    unavailable.
-   Add audio extraction and timestamped speech transcription.
-   Extract representative video frames using FFmpeg or OpenCV.
-   Use a vision-capable Gemini model to describe slides, diagrams,
    charts, and on-screen code.
-   Add multimodal retrieval over transcript passages and visual frame
    descriptions.
-   Introduce overlapping, sentence-aware, or token-aware chunking.
-   Use persistent ChromaDB storage and separate collections for
    multiple videos.
-   Add source timestamps and clickable links to relevant video moments.
-   Add automated tests for URL parsing, transcript chunking, indexing,
    retrieval, and agent fallback behavior.
-   Add API health checks that validate authentication instead of only
    checking whether environment variables exist.

## Troubleshooting

### No transcript is available

The video may have captions disabled, be restricted, be unavailable, or
block transcript access. Try a video with accessible captions.

### Gemini authentication or model error

Check that `GOOGLE_API_KEY` is valid, that the account has access to the
configured model, and that the model identifier is currently supported.

### Tavily authentication error

Check that `TAVILY_API_KEY` is valid and active. The Streamlit API
status indicator checks key presence, not successful authentication.

### No relevant transcript chunks are retrieved

Confirm that indexing completed, that the correct active ChromaDB
collection is passed to `run_agent()`, and that the video has enough
useful transcript text.

### Clear or restart the application

Stop Streamlit with `Ctrl+C` and restart:

``` bash
streamlit run app.py
```

Because the current ChromaDB client is in-memory, a process restart
requires loading and indexing the video again.

## Security

-   Keep `.env` out of Git.
-   Never commit API keys, tokens, credentials, or private
    configuration.
-   If a real API key has been exposed publicly, revoke or rotate it.
-   Review files before pushing the repository to GitHub.

## License

Choose and add a license before publishing or accepting contributions.
If you have not selected one, do not imply that the project is already
open-source under a particular license.
