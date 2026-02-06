# Building a RAG System from Scratch

A hands-on tutorial for intermediate developers who want to understand how Retrieval-Augmented Generation (RAG) works at a fundamental level.

## What You'll Learn

- How **embeddings** capture semantic meaning
- Why **vector databases** enable fast similarity search
- How to **chunk documents** for effective retrieval
- Building a complete **RAG pipeline** from scratch
- **Debugging** retrieval vs generation issues
- **ChromaDB internals** (bonus deep-dive)

## Prerequisites

**Knowledge:**
- Basic Python (functions, classes, packages)
- Familiarity with LLMs (what they are, how to use them)
- Basic understanding of APIs

**Not required:**
- Machine learning expertise
- Linear algebra (though it helps with intuition)

## Setup

### 1. Clone and install dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### 2. Configure API keys

Create a `.env` file in this directory:

```bash
OPENAI_API_KEY=sk-your-key-here
```

For the `llm` CLI tool, also run:
```bash
llm keys set openai
```

### 3. Prepare your documents

The tutorial indexes markdown files for the RAG system. You have three options:

**Option A: Use your own docs**
```bash
export DOCS_PATH=/path/to/your/markdown/docs
```

**Option B: Create sample docs**
```bash
mkdir sample_docs
echo "# Hello World\n\nThis is a sample document." > sample_docs/hello.md
```

**Option C: Edit the notebook directly**
Modify the `DOCS_PATH` variable in the Document Processing section.

### 4. Run the tutorial

```bash
# Jupyter
jupyter lab rag.ipynb

# Or Marimo (interactive)
marimo edit rag.py
```

## CLI Usage

The RAG pipeline is also available as a command-line tool and Python library.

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

### Library usage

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

### Configuration

All settings can be provided via CLI flags, environment variables, or `.env` file. CLI flags take highest precedence.

| CLI Flag | Env Var | Default |
|----------|---------|---------|
| `--docs-path` | `DOCS_PATH` | — |
| `--collection` | `COLLECTION_NAME` | `rag_docs` |
| `--chroma-db-path` | `CHROMA_DB_PATH` | `./chroma_db` |
| `--chunk-size` | `CHUNK_SIZE` | `500` |
| `--chunk-overlap` | `CHUNK_OVERLAP` | `50` |
| `--model` | `LLM_MODEL` | `gpt-4o-mini` |
| `--n-chunks` | `N_CHUNKS` | `5` |

## Tutorial Structure

| Section | Topics |
|---------|--------|
| **1. Embeddings** | What embeddings are, cosine similarity, visualization with UMAP |
| **2. Vector Stores** | ChromaDB basics, querying, metadata filtering |
| **3. Document Processing** | Loading files, chunking strategies, building the index |
| **4. RAG Pipeline** | Connecting retrieval to generation, prompt patterns |
| **5. Debugging** | Top-k tuning, retrieval debugging techniques |
| **Bonus** | ChromaDB storage architecture, HNSW algorithm |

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
- Set `DOCS_PATH` environment variable or create `./sample_docs/`
- See Step 3 above

**ChromaDB errors on restart**
- Delete `./chroma_db/` folder and re-run the indexing cells

## License

MIT
