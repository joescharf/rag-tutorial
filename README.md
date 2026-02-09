# Building a RAG System from Scratch

A hands-on tutorial for developers who want to understand how Retrieval-Augmented Generation (RAG) works at a fundamental level. Built by [Joe Scharf](https://joescharf.com)

## What You'll Learn

- How **embeddings** capture semantic meaning
- Why **vector databases** enable fast similarity search
- How to **chunk documents** for effective retrieval
- Building a complete **RAG pipeline** from scratch
- **Debugging** retrieval vs generation issues
- **ChromaDB internals** (bonus deep-dive)

## What's Included

This project has two parts:

1. **Tutorial Notebook** (`rag.ipynb`) — A step-by-step Jupyter notebook that teaches RAG concepts interactively. Work through it cell-by-cell to understand how each piece works.
2. **CLI & Library** (`rag_cli.py`, `rag_pipeline.py`) — A reusable command-line tool and Python library that packages the same RAG pipeline for practical use on your own documents.

## Prerequisites

**Software:**

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) — fast Python package and project manager (see below)
- An OpenAI API key

**Knowledge:**

- Basic Python (functions, classes, packages)
- Familiarity with LLMs (what they are, how to use them)
- Basic understanding of APIs

**Not required:**

- Machine learning expertise
- Linear algebra (though it helps with intuition)

## Getting Started with `uv`

This project uses [`uv`](https://docs.astral.sh/uv/) to manage Python dependencies. `uv` is a fast Python package and project manager written in Rust. It replaces `pip`, `pip-tools`, `virtualenv`, and more in a single tool.

**Install `uv`:**

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# macOS (Homebrew)
brew install uv
```

For other platforms, see the [uv installation docs](https://docs.astral.sh/uv/getting-started/installation/).

**How `uv` is used here:**

- `uv sync` — installs all dependencies from `pyproject.toml` / `uv.lock` into a virtual environment
- `uv run <command>` — runs a command inside the managed virtual environment (e.g. `uv run jupyter lab`, `uv run rag-tutorial query ...`)

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd rag-tutorial
uv sync
```

### 2. Configure API keys

Copy the example environment file and add your OpenAI API key:

```bash
cp example.env .env
```

Edit `.env` and replace the placeholder with your actual key:

```bash
OPENAI_API_KEY=sk-your-actual-key-here
```

For the `llm` CLI tool, also run:

```bash
uv run llm keys set openai
```

### 3. Prepare your documents

The RAG system indexes text documents (`.md`, `.txt`, `.rst` files) for retrieval. You have three options:

**Option A: Use your own docs**

```bash
# Set in your .env file:
DOCS_PATH=/path/to/your/docs
```

**Option B: Create sample docs**

```bash
mkdir sample_docs
echo "# Hello World\n\nThis is a sample document." > sample_docs/hello.md
```

**Option C: Edit the notebook directly**
Update the `DOCS_PATH` variable in the notebook's setup cell (see below).

### 4. Run the tutorial

```bash
uv run jupyter lab rag.ipynb
```

## Using the Notebook

The notebook (`rag.ipynb`) walks through building a RAG system step-by-step. Before running cells:

**Important:** The notebook contains a `DOCS_PATH` variable in the setup cells that points to a local path. You must update this to point to your own documents directory. Look for lines like:

```python
DOCS_PATH = Path("/path/to/your/docs")  # <-- CHANGE THIS
```

Set it to match your `DOCS_PATH` from Step 3, or point it at `./sample_docs` if you created sample documents.

## CLI Usage

The RAG pipeline is also available as a command-line tool.

### Index documents

```bash
uv run rag-tutorial index --docs-path /path/to/your/docs
```

Options:

- `--docs-path` — path to documents directory (or set `DOCS_PATH` env var)
- `--collection` — ChromaDB collection name (default: `rag_docs`)
- `--chroma-db-path` — ChromaDB storage path (default: `./chroma_db`)
- `--chunk-size` — chunk size in characters (default: 500)
- `--chunk-overlap` — chunk overlap in characters (default: 50)

### Query

```bash
uv run rag-tutorial query "How do I create a database snapshot?"
```

Options:

- `--model` — LLM model name (default: `gpt-4o-mini`)
- `--n-chunks` — number of chunks to retrieve (default: 5)
- `--collection` — ChromaDB collection name (default: `rag_docs`)
- `--chroma-db-path` — ChromaDB storage path (default: `./chroma_db`)

### Library Usage

```python
from rag_pipeline import config_from_env, index_documents, rag_query

# Index
config = config_from_env(docs_path="/path/to/docs")
index_documents(config)

# Query
result = rag_query("How do I create a snapshot?", config)
print(result["answer"])
print(result["sources"])
```

## Configuration

All settings can be provided via CLI flags, environment variables, or `.env` file. CLI flags take highest precedence. See `example.env` for a complete template.

| Setting           | CLI Flag           | Env Var                 | Default            |
| ----------------- | ------------------ | ----------------------- | ------------------ |
| Documents path    | `--docs-path`      | `DOCS_PATH`             | —                  |
| Collection name   | `--collection`     | `COLLECTION_NAME`       | `rag_docs`         |
| ChromaDB path     | `--chroma-db-path` | `CHROMA_DB_PATH`        | `./chroma_db`      |
| Chunk size        | `--chunk-size`     | `CHUNK_SIZE`            | `500`              |
| Chunk overlap     | `--chunk-overlap`  | `CHUNK_OVERLAP`         | `50`               |
| LLM model         | `--model`          | `LLM_MODEL`             | `gpt-4o-mini`      |
| Retrieval chunks  | `--n-chunks`       | `N_CHUNKS`              | `5`                |
| Custom embeddings | —                  | `USE_CUSTOM_EMBEDDINGS` | `false`            |
| Embedding model   | —                  | `EMBEDDING_MODEL`       | `all-MiniLM-L6-v2` |
| Batch size        | —                  | `BATCH_SIZE`            | `50`               |

Settings without a CLI flag can be configured via environment variables or the `.env` file, or passed as arguments when using the library directly.

## Tutorial Structure

| Section                    | Topics                                                          |
| -------------------------- | --------------------------------------------------------------- |
| **1. Embeddings**          | What embeddings are, cosine similarity, visualization with UMAP |
| **2. Vector Stores**       | ChromaDB basics, querying, metadata filtering                   |
| **3. Document Processing** | Loading files, chunking strategies, building the index          |
| **4. RAG Pipeline**        | Connecting retrieval to generation, prompt patterns             |
| **5. Debugging**           | Top-k tuning, retrieval debugging techniques                    |
| **Bonus**                  | ChromaDB storage architecture, HNSW algorithm                   |

## Tech Stack

- **Embeddings**: [Sentence Transformers](https://sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/)
- **LLM**: GPT-4o-mini via [llm](https://llm.datasette.io/)
- **Chunking**: [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)

## Troubleshooting

**"OPENAI_API_KEY not found"**

- Ensure your `.env` file exists and contains the key
- Run `source .env` or restart your notebook kernel

**"Documents path not found"**

- Set `DOCS_PATH` in your `.env` file or create `./sample_docs/`
- See Step 3 above

**ChromaDB errors on restart**

- Delete `./chroma_db/` folder and re-run the indexing cells

**"Module not found" or import errors**

- Make sure you're running commands with `uv run` (e.g. `uv run jupyter lab`, not bare `jupyter lab`)
- Run `uv sync` to ensure all dependencies are installed

## License

MIT
