# Local RAG Assistant

A fully offline document Q&A assistant built with [Microsoft Foundry Local](https://learn.microsoft.com/azure/ai-foundry/foundry-local/what-is-foundry-local),
following the Retrieval-Augmented Generation (RAG) pattern described in the Microsoft Tech
Community post
["Building Your First Local RAG Application with Foundry Local"](https://techcommunity.microsoft.com/blog/azuredevcommunityblog/building-your-first-local-rag-application-with-foundry-local/4501968).

Ask a question, and the assistant retrieves the most relevant passages from a local set of
`.txt` documents (via embeddings + cosine similarity, stored in SQLite) and feeds them to a
local LLM to generate a grounded, cited answer — with no internet connection required at
inference time.

## Architecture

```
User question
     │
     ▼
Query translation (LLM, ensures the search query is in English)
     │
     ▼
Embedding model (qwen3-embedding-0.6b via Foundry Local)
     │
     ▼
Cosine-similarity search over SQLite (knowledge_base.db) ── top-K chunks + source files
     │
     ▼
Chat model (phi-3.5-mini via Foundry Local), prompted with:
  "Answer ONLY from this context, cite the source file, or say you don't know"
     │
     ▼
Answer (CLI or Streamlit)
```

## Project layout

| File / folder            | Purpose                                                             |
|---------------------------|----------------------------------------------------------------------|
| `documents/`              | Source `.txt` files that make up the knowledge base                 |
| `document_loader.py`      | Reads every file in `documents/`, splits into paragraph chunks       |
| `embeddings.py`            | Wraps the Foundry Local embedding client                             |
| `database.py`              | SQLite schema + save/fetch for `(text, embedding, source)` rows      |
| `retrieval.py`             | Cosine-similarity search returning top-K `(score, text, source)`     |
| `llm.py`                   | Query translation + grounded, cited answer generation                |
| `rag_pipeline.py`          | Shared init/ingest/answer logic used by both `main.py` and `app_ui.py` |
| `main.py`                  | CLI chat loop                                                        |
| `app_ui.py`                | Streamlit web UI                                                     |
| `.streamlit/config.toml`   | Localhost-only server, no telemetry, no tracebacks in the page       |
| `test_security.py`         | Security regression tests, run without any model                     |
| `eval/`                    | Test question set + evaluation script                                |
| `test_database.py`, `test_embeddings.py`, `test_llm.py` | Standalone smoke tests for each Foundry Local component |

## Setup

1. Create/activate a virtual environment and install dependencies:

   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

2. Install [Foundry Local](https://learn.microsoft.com/azure/ai-foundry/foundry-local/get-started)
   on your machine (the SDK talks to a local Foundry Local runtime/CLI installation).

3. On first run, the embedding model (`qwen3-embedding-0.6b`) and chat model (`phi-3.5-mini`)
   are downloaded automatically and cached locally — this requires internet access once, after
   which the assistant runs fully offline.

## Running it

**CLI:**

```
python main.py
```

Type questions at the `You:` prompt; type `exit` to quit.

**Streamlit web UI:**

```
streamlit run app_ui.py
```

Both entry points share the same ingestion and retrieval logic in `rag_pipeline.py` — there
is no separate "index" step; documents in `documents/` are (re-)chunked, embedded, and stored
in `knowledge_base.db` each time the app starts.

## Adding your own documents

Drop additional `.txt` files into `documents/`. Paragraphs (separated by a blank line) become
the retrieval chunks, and the filename becomes the citation source shown in answers. Restart
the app to re-ingest.

## Evaluation

`eval/test_questions.json` contains a mix of answerable and deliberately unanswerable
questions (covering the "I cannot find the answer in the provided documents" fallback path
and edge cases like an empty query). Run:

```
python eval/run_eval.py
```

This prints a PASS/FAIL per question (based on whether the fallback phrase was triggered as
expected) along with the retrieved sources and response time, and writes the full log to
`eval/eval_results.txt`.

## Security notes

- The web UI listens on `127.0.0.1` only and has no login. Run it from the project folder so
  `.streamlit/config.toml` is applied, and do not expose it to a network.
- Answers and passages are shown as plain text, so content in a document cannot make the
  browser load remote images.
- Document text still reaches the model. A document can contain instructions that skew an
  answer, so only add files you trust and check the retrieved sources. The model has no tools
  and cannot run anything.
- `knowledge_base.db` holds your document text unencrypted. It is git-ignored.

Run the security tests with `python -m unittest test_security`.

## Known limitations

- Retrieval is brute-force cosine similarity over all stored embeddings in Python — fine for
  a small local knowledge base (tens to low hundreds of chunks), not built to scale further.
- Chunking is a simple blank-line paragraph split; documents without paragraph breaks won't
  chunk meaningfully.
- Single-machine, single-user design — `knowledge_base.db` is a local file, not a shared store.

## Possible next steps

- Swap the Streamlit UI for a Next.js frontend talking to a small FastAPI wrapper around
  `rag_pipeline.answer_query`, if a richer/typed frontend is wanted later.
