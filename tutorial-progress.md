# RAG Tutorial Progress

## Technology Stack
- **LLM Interface**: `llm` (datasette.io)
- **Embeddings**: Sentence Transformers (local)
- **Vector Store**: ChromaDB
- **Data**: User's own markdown/text files

---

## Section 1: Understanding Embeddings - COMPLETED

### Key Concepts Covered

1. **What are Embeddings?**
   - Text → dense vector representation (384 dimensions with MiniLM)
   - Semantic meaning encoded in vector space
   - Similar concepts = similar vectors (nearby in space)

2. **Sentence Transformers**
   - Model: `all-MiniLM-L6-v2` (fast, good quality, 384 dimensions)
   - `model.encode(sentences)` returns numpy array of embeddings

3. **Cosine Similarity**
   - Measures angle between vectors
   - 1.0 = identical meaning, 0.0 = unrelated
   - Used `sklearn.metrics.pairwise.cosine_similarity`

4. **Visualization with UMAP**
   - Reduces 384D → 2D while preserving relative distances
   - Similar sentences cluster together visually

5. **Semantic Search Preview**
   - Query embedding compared to document embeddings
   - Find top-k most similar by cosine similarity
   - Works with meaning, not just keyword matching

### Code Written

```python
# Cell 1: Load model
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

# Cell 2: Create embeddings
sentences = [
    "The cat sat on the mat",
    "A kitten rested on the rug",
    "Dogs love to play fetch",
    "Python is a programming language",
    "Machine learning models need data",
    "The feline lounged on the carpet",
]
embeddings = model.encode(sentences)

# Cell 3: Similarity matrix
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
similarity_matrix = cosine_similarity(embeddings)
df = pd.DataFrame(similarity_matrix, ...)

# Cell 4: UMAP visualization
import umap
import plotly.express as px
reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=3, min_dist=0.1)
embeddings_2d = reducer.fit_transform(embeddings)
# Plotly scatter plot

# Cell 5: Semantic search function
def find_similar(query, sentences, model, top_k=3):
    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = similarities.argsort()[::-1][:top_k]
    # Print results
```

### Key Insights
- "Python programming" and "ML models" have low similarity despite both being tech - they capture *meaning*, not topic
- Cat/kitten/feline cluster together even with different words
- Semantic search finds relevant results without keyword matching

---

## Section 2: Vector Stores with ChromaDB - COMPLETED

### Key Concepts Covered

1. **Why Vector Databases?**
   - Efficient similarity search at scale (ANN algorithms)
   - Persistence to disk
   - Metadata filtering

2. **ChromaDB Basics**
   - `chromadb.Client()` - create client
   - `client.create_collection()` - create a collection (like a table)
   - Collection stores: ids, documents, embeddings, metadatas

3. **Adding Documents**
   - `collection.add(ids, documents, embeddings, metadatas)`
   - Can provide pre-computed embeddings or let ChromaDB compute them

4. **Similarity Search**
   - `collection.query(query_embeddings, n_results, include)`
   - Returns distances (lower = more similar) - inverse of similarity
   - Include options: documents, distances, metadatas, embeddings

5. **Metadata Filtering**
   - `where={"field": "value"}` filter in queries
   - Useful for filtering by source, date, category, etc.

### Code Written

```python
# Cell: Create collection
import chromadb
client = chromadb.Client()
collection = client.create_collection(name="my_sentences")

# Cell: Add documents
collection.add(
    ids=[f"doc_{i}" for i in range(len(sentences))],
    documents=sentences,
    embeddings=embeddings.tolist(),
    metadatas=[{"source": "tutorial", "index": i} for i in range(len(sentences))]
)

# Cell: Query function
def search_collection(query, n_results=3):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )
    return results

# Cell: Metadata filtering
results = collection.query(
    query_embeddings=...,
    n_results=3,
    where={"source": "tutorial"}
)
```

---

## Section 3: Document Processing - COMPLETED

### Key Concepts Covered

1. **Loading Markdown Files**
   - `pathlib.Path.rglob("*.md")` to find all files
   - Store content + metadata (path, filename, relative_path)

2. **Why Chunking?**
   - Large docs exceed model context limits
   - Embeddings become "blurry averages" on long text
   - Smaller chunks = more precise retrieval

3. **Chunking Strategies**
   - Fixed-size with overlap (naive but works)
   - LangChain `RecursiveCharacterTextSplitter` (smarter - splits on natural boundaries)
   - Overlap prevents losing context at chunk boundaries

4. **Building the Index**
   - Process all docs → chunks with unique IDs
   - Embed all chunks (batch for progress visibility)
   - Store in ChromaDB with metadata for source attribution

### Code Written

```python
# Load docs
DOCS_PATH = Path("/Users/joescharf/app/dbsnapper/docs/docs")
docs = []
for md_file in DOCS_PATH.rglob("*.md"):
    content = md_file.read_text(encoding="utf-8")
    docs.append({"content": content, "relative_path": str(md_file.relative_to(DOCS_PATH)), ...})

# Chunk with LangChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
lc_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
all_chunks = []
for doc in docs:
    chunks = lc_splitter.split_text(doc['content'])
    for i, chunk in enumerate(chunks):
        all_chunks.append({"id": f"{safe_id}_{i}", "content": chunk, "metadata": {...}})

# Embed and index (780 chunks from 51 docs)
chunk_embeddings = model.encode(chunk_texts, show_progress_bar=True)
docs_collection.add(ids, documents, embeddings, metadatas)
```

### Key Insights
- 51 markdown files → 780 chunks at 500 char chunk size
- Unique IDs need full path, not just filename (duplicates exist)
- Batching embeddings shows progress and avoids timeouts

---

## Section 4: The RAG Pipeline - COMPLETED

### Key Concepts Covered

1. **The RAG Flow**
   ```
   Query → Embed → Retrieve chunks → Build prompt → LLM generates answer
   ```

2. **Prompt Construction**
   - Include retrieved context in prompt
   - Tell LLM to answer from context only
   - Handle "I don't know" for out-of-scope questions

3. **Using `llm` Library**
   - `llm.get_model("gpt-4o-mini")` - get model
   - `model.prompt(text)` - generate response
   - `response.text()` - extract text

4. **Source Attribution**
   - Track which files contributed to answer
   - Return sources alongside answer

### Code Written

```python
def rag_query(question, n_chunks=5):
    # 1. Retrieve relevant chunks
    query_embedding = model.encode([question]).tolist()
    results = docs_collection.query(query_embeddings=query_embedding, n_results=n_chunks, ...)

    # 2. Build context from chunks
    context = "\n\n---\n\n".join([f"[Source: {meta['source']}]\n{doc}" for doc, meta in ...])

    # 3. Build RAG prompt
    prompt = f"""Answer based on context. If not in context, say "I don't have enough information."
    Context: {context}
    Question: {question}"""

    # 4. Generate with LLM
    llm_model = llm.get_model("gpt-4o-mini")
    response = llm_model.prompt(prompt)

    return {"answer": response.text(), "sources": sources}
```

### Key Insights
- Out-of-scope questions correctly return "I don't have enough information"
- Source attribution helps verify answers
- Works with semantic queries, not just keyword matches

---

## Section 5: Experimentation - IN PROGRESS

### Topics Covered

1. **Top-k Tuning**
   - More chunks = better recall, more noise, higher cost
   - Fewer chunks = more focused, might miss info
   - Compare with `compare_top_k()` function

2. **Debug Retrieval**
   - `debug_retrieval()` shows exactly what chunks are retrieved
   - Helps understand when retrieval succeeds/fails
   - Look at distances to gauge relevance

---

## Bonus: ChromaDB Internals - COMPLETED

### Storage Architecture

```
chroma_db/
├── <uuid>/                   # Collection folder
│   ├── data_level0.bin       # Vector embeddings (HNSW index)
│   ├── header.bin            # Index metadata
│   ├── length.bin            # Vector dimensions
│   └── link_lists.bin        # HNSW graph connections
└── chroma.sqlite3            # Metadata DB (docs, IDs, metadata)
```

### What's Stored Where
- **SQLite** (`chroma.sqlite3`): Collection config, document text, IDs, metadata as key-value pairs
- **Binary files**: Raw vector data + HNSW graph structure

### HNSW Algorithm (Hierarchical Navigable Small World)
- Multi-layer graph where similar vectors are connected as neighbors
- Search starts at sparse top layer (big jumps), descends to dense bottom layer (precise)
- Complexity: O(log n) instead of O(n) brute force
- Config parameters: `max_neighbors` (M=16), `ef_construction`, `ef_search`

### Key Insight
With 780 vectors, HNSW visits ~30-50 nodes per query instead of all 780. At 1M vectors, it visits ~20 nodes instead of 1,000,000.

---

## Summary

You've built a complete RAG system and understand:
1. **Embeddings**: Text → vectors where meaning = proximity
2. **Vector DBs**: HNSW indexes for O(log n) similarity search
3. **Chunking**: Split docs for precise retrieval
4. **RAG Pipeline**: Query → Retrieve → Augment → Generate
5. **ChromaDB Internals**: SQLite + binary HNSW storage
