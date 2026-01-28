import marimo

__generated_with = "0.19.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Building a RAG System from Scratch

    ## What is RAG?

    **Retrieval-Augmented Generation (RAG)** is a technique that enhances Large Language Models by providing them with relevant context from your own data before generating a response.

    ### The Problem RAG Solves

    LLMs have two key limitations:
    1. **Knowledge cutoff** - They only know what was in their training data
    2. **No access to your data** - They can't read your docs, codebase, or internal knowledge

    RAG bridges this gap by:
    ```
    User Question → Search Your Data → Retrieve Relevant Chunks → Augment Prompt → LLM Generates Answer
    ```

    ### What We'll Build Today

    In this tutorial, we'll build a complete RAG system that can answer questions about the DBSnapper documentation:

    1. **Embeddings** - Convert text to vectors that capture meaning
    2. **Vector Store** - Store and efficiently search embeddings with ChromaDB
    3. **Document Processing** - Load and chunk documents for retrieval
    4. **RAG Pipeline** - Connect retrieval to generation
    5. **Experimentation** - Debug and tune the system
    6. **Bonus: Internals** - Understand how ChromaDB stores vectors

    ### Tech Stack
    - **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`)
    - **Vector Store**: ChromaDB
    - **LLM**: GPT-4o-mini (via `llm` library)
    - **Data**: Markdown documentation files
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    First, load environment variables from `.env` file. Create a `.env` file in this directory with:
    ```
    OPENAI_API_KEY=sk-your-key-here
    ```
    """)
    return


@app.cell
def _():
    from dotenv import load_dotenv
    load_dotenv()  # Load environment variables from .env file
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Quick Start: Getting Embeddings

    Before diving into the tutorial, let's see how easy it is to get embeddings.

    ### Option 1: The `llm` CLI Tool

    [llm](https://llm.datasette.io/) is a command-line tool and Python library from Simon Willison (Datasette). It provides a unified interface to many LLM providers.  Set your API keys and interact with models from command line or via Python library.

    ```bash
    # Install and configure
    uv tool install llm # or pip install llm
    llm install llm-anthropic # install anthropic plugin
    llm keys set openai  # Enter your API key
    llm keys set anthropic  # Enter your API key
    ```

    ### Option 2: OpenAI Python SDK Directly

    You can also use the OpenAI SDK directly:

    ```python
    from openai import OpenAI
    client = OpenAI()

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input="my happy hound"
    )
    vector = response.data[0].embedding
    print(vector[:10])  # First 10 dimensions
    ```

    Both approaches work - `llm` is convenient for CLI usage and supports multiple providers, while the OpenAI SDK gives you direct access to all API features.

    Let's try the `llm` approach first:
    """)
    return


@app.cell
def _():
    import llm
    embeddding_string = 'Embeddings are fun!'
    embedding_model = llm.get_embedding_model('3-small')
    _vector = embedding_model.embed(embeddding_string)
    print('Dimensions:', len(_vector))
    print(_vector[:100])
    return embeddding_string, llm


@app.cell
def _(embeddding_string):
    from openai import OpenAI
    client = OpenAI()
    response = client.embeddings.create(model='text-embedding-3-small', input=embeddding_string)
    _vector = response.data[0].embedding
    print('Dimensions:', len(_vector))
    # print the dimension of the embedding vector
    print(_vector[:100])  # First 100 dimensions
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Section 1: Understanding Embeddings

    ## What are Embeddings?

    Embeddings are **dense vector representations** of text where semantic meaning is encoded as position in a high-dimensional space.

    ### Key Insight
    > **Similar meaning = Similar vectors = Close in space**

    For example:
    - "cat" and "kitten" → vectors very close together
    - "cat" and "database" → vectors far apart

    ### Why This Matters for RAG

    When we search for relevant documents, we:
    1. Convert the query to a vector
    2. Find document vectors that are closest
    3. Return those documents as context

    This finds **semantically similar** content, not just keyword matches.

    ### Embedding Models

    We'll use `all-MiniLM-L6-v2` from [Sentence Transformers](https://sbert.net/):
    - **384 dimensions** per embedding
    - Fast and runs locally
    - Good quality for most use cases
    - Open source
    - Includes additional [pretrained models](https://sbert.net/docs/sentence_transformer/pretrained_models.html) for different needs

    Other options: OpenAI's `text-embedding-3-small`, Cohere embeddings, etc.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Embedding Models vs Foundation Models

    Understanding the difference between embedding models and foundation models (LLMs) is key to understanding RAG.

    | Aspect | Foundation Models (LLMs) | Embedding Models |
    |--------|--------------------------|------------------|
    | **Architecture** | Decoder-only (GPT) or Encoder-Decoder (T5) | Encoder-only (BERT-based) |
    | **Output** | Sequences of text tokens | Fixed-size dense vectors |
    | **Parameters** | Billions (7B - 400B+) | Millions (22M - 335M) |
    | **Use Case** | Text generation, reasoning, Q&A | Similarity search, clustering |

    ### How They're Trained

    **Foundation Models** are trained with **next-token prediction**:
    ```
    Input:  "The cat sat on the ___"
    Target: "mat"
    Loss:   How wrong was the prediction?
    ```
    The model learns language patterns by predicting what comes next, billions of times across massive text corpora.

    **Embedding Models** are trained with **contrastive learning**:
    ```
    Anchor:   "The cat sat on the mat"
    Positive: "A kitten rested on the rug"    → Pull closer
    Negative: "Python is a programming language" → Push apart
    ```

    Common training approaches:
    - **Contrastive Loss**: Maximize similarity for positive pairs, minimize for negatives
    - **Triplet Loss**: Learn that anchor is closer to positive than to negative
    - **Training Data**: Sentence pairs, paraphrases, NLI datasets (entailment/contradiction)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why RAG Needs Both

    ```
    ┌─────────────────────────────────────────────────────────────┐
    │                    RAG Pipeline                              │
    ├─────────────────────────────────────────────────────────────┤
    │                                                              │
    │  User Question: "How do I create a snapshot?"               │
    │       │                                                      │
    │       ▼                                                      │
    │  ┌─────────────────┐                                        │
    │  │ EMBEDDING MODEL │  Small, fast, specialized for search   │
    │  │ (22M params)    │  → Converts question to vector         │
    │  └─────────────────┘                                        │
    │       │                                                      │
    │       ▼                                                      │
    │  [ Vector Search ] → Retrieved chunks about snapshots       │
    │       │                                                      │
    │       ▼                                                      │
    │  ┌─────────────────┐                                        │
    │  │ FOUNDATION MODEL│  Large, powerful, generates answers    │
    │  │ (7B-70B params) │  → Uses chunks to answer question      │
    │  └─────────────────┘                                        │
    │       │                                                      │
    │       ▼                                                      │
    │  Answer: "To create a snapshot, use the `snapshot` command" │
    │                                                              │
    └─────────────────────────────────────────────────────────────┘
    ```

    Each model is specialized:
    - **Embedding models** are optimized to understand *similarity* - they know "kitten" ≈ "cat"
    - **Foundation models** are optimized to *generate* coherent, helpful responses

    Using both gives you the best of both worlds: efficient retrieval + intelligent generation.
    """)
    return


@app.cell
def _():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print(f"Model loaded!")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
    return (model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Creating Embeddings

    Now let's embed some sample sentences and see what we get. Notice we've chosen sentences with varying semantic similarity:
    - Three sentences about cats (different words, same meaning)
    - One about dogs
    - Two about tech topics
    """)
    return


@app.cell
def _(model):
    # Sample sentences - notice some are semantically similar
    sentences = [
        "The cat sat on the mat",
        "A kitten rested on the rug",
        "Dogs love to play fetch",
        "Python is a programming language",
        "Machine learning models need data",
        "The feline lounged on the carpet",
    ]

    # Create embeddings
    embeddings = model.encode(sentences)

    print(f"Shape: {embeddings.shape}")  # (6 sentences, 384 dimensions)
    print(f"\nFirst sentence embedding (first 10 values):")
    print(embeddings[0][:10])
    return embeddings, sentences


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Measuring Similarity with Cosine Similarity

    How do we determine if two vectors are "close"? We use **cosine similarity**, which measures the angle between vectors.

    ```
    cosine_similarity = cos(θ) = (A · B) / (||A|| × ||B||)
    ```

    ### Interpretation
    | Score | Meaning |
    |-------|---------|
    | 1.0 | Identical meaning |
    | 0.7-0.9 | Very similar |
    | 0.4-0.6 | Somewhat related |
    | 0.0 | Unrelated |
    | -1.0 | Opposite meaning |

    Let's compute similarity between all our sentences to see which cluster together:
    """)
    return


@app.cell
def _(embeddings, sentences):
    from sklearn.metrics.pairwise import cosine_similarity
    import pandas as pd
    similarity_matrix = cosine_similarity(embeddings)
    # Compute similarity between all pairs
    df = pd.DataFrame(similarity_matrix, index=[s[:30] + '...' if len(s) > 30 else s for s in sentences], columns=[f'S{_i}' for _i in range(len(sentences))])
    print('Similarity Matrix (1.0 = identical, 0.0 = unrelated):\n')
    # Make it readable
    print(df.round(2))
    return (cosine_similarity,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualizing Embeddings with UMAP

    384 dimensions is impossible to visualize directly. We use **UMAP** (Uniform Manifold Approximation and Projection) to reduce dimensions while preserving relative distances.

    ### What UMAP Does
    - Compresses 384D → 2D
    - Points that are close in 384D stay close in 2D
    - Clusters of similar meaning become visible

    This is for **visualization only** - we always search in the full 384D space for accuracy.
    """)
    return


@app.cell
def _(embeddings, sentences):
    import umap
    import plotly.express as px

    # Reduce 384 dimensions → 2 dimensions
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=3, min_dist=0.1)
    embeddings_2d = reducer.fit_transform(embeddings)

    # Create interactive plot
    fig = px.scatter(
        x=embeddings_2d[:, 0],
        y=embeddings_2d[:, 1],
        text=sentences,
        title="Sentence Embeddings in 2D Space"
    )
    fig.update_traces(textposition="top center", marker=dict(size=12))
    fig.update_layout(height=500, showlegend=False)
    fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Semantic Search Preview

    Now we can build a simple semantic search. The algorithm:

    1. **Embed the query** - Convert user's question to a vector
    2. **Compare to all documents** - Compute cosine similarity with each
    3. **Return top-k** - Sort by similarity, return the best matches

    ### Why This is Powerful

    Traditional keyword search: "Where is the **cat**?" only matches documents containing "cat"

    Semantic search: "Where is the **cat**?" also finds:
    - "The **kitten** is on the mat"
    - "A **feline** lounged on the carpet"

    It understands **meaning**, not just words.
    """)
    return


@app.cell
def _(cosine_similarity, embeddings, model, sentences):
    def find_similar(query, sentences, model, top_k=3):
        """Find the top_k most similar sentences to a query."""
        query_embedding = model.encode([query])  # Embed the query
        similarities = cosine_similarity(query_embedding, embeddings)[0]
        top_indices = similarities.argsort()[::-1][:top_k]
        print(f"Query: '{query}'\n")  # Compute similarities
        print('Most similar sentences:')
        for _i, idx in enumerate(top_indices):
            print(f'  {_i + 1}. [{similarities[idx]:.3f}] {sentences[idx]}')  # Get top-k indices
    find_similar('Where is the cat?', sentences, model)
    find_similar('Tell me about programming languages.', sentences, model)
    # Try some queries
    find_similar('Fetch my car, please.', sentences, model)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Section 2: Vector Stores with ChromaDB

    ## Why Vector Databases?

    Our simple search above works, but has problems at scale:

    | Problem | Impact |
    |---------|--------|
    | **O(n) search** | Compare query to ALL vectors - slow at millions of docs |
    | **No persistence** | Embeddings lost when Python exits |
    | **No metadata** | Can't filter by date, source, category, etc. |

    ### Vector Database Solutions

    Vector databases solve these with:
    - **Approximate Nearest Neighbor (ANN)** algorithms - O(log n) search
    - **Persistent storage** - Save to disk
    - **Metadata filtering** - Query with conditions

    ### ChromaDB

    We'll use ChromaDB - it's simple, Pythonic, and great for learning:
    - Embedded (runs in-process) or client-server
    - SQLite + binary storage
    - Open source
    """)
    return


@app.cell
def _():
    import chromadb
    client_1 = chromadb.Client()
    # Create a client (in-memory for now)
    collection = client_1.create_collection(name='my_sentences', metadata={'description': 'Learning RAG tutorial'})
    print(f'Collection created: {collection.name}')
    # Create a collection - like a table for vectors
    print(f'Count: {collection.count()}')
    return chromadb, client_1, collection


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Adding Documents to ChromaDB

    ChromaDB stores four things per document:
    - **id** - Unique identifier (required)
    - **document** - The original text (optional but useful)
    - **embedding** - The vector representation
    - **metadata** - Key-value pairs for filtering
    """)
    return


@app.cell
def _(collection, embeddings, sentences):
    # Add documents with our pre-computed embeddings
    collection.add(ids=[f'doc_{_i}' for _i in range(len(sentences))], documents=sentences, embeddings=embeddings.tolist(), metadatas=[{'source': 'tutorial', 'index': _i} for _i in range(len(sentences))])
    print(f'Added {collection.count()} documents')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Querying ChromaDB

    ChromaDB's `query()` method:
    1. Takes your query embedding
    2. Finds the `n_results` closest vectors
    3. Returns documents, distances, and metadata

    ### Distance vs Similarity

    ChromaDB returns **distance** (lower = more similar), not similarity:
    - Distance 0.0 = identical
    - Distance 0.5 = fairly similar
    - Distance 1.0+ = dissimilar

    This is the inverse of cosine similarity: `distance ≈ 1 - similarity`
    """)
    return


@app.cell
def _(collection, model):
    def search_collection(query, n_results=3):
        """Search the collection using semantic similarity."""
        query_embedding = model.encode([query]).tolist()  # Embed the query using our model
        results = collection.query(query_embeddings=query_embedding, n_results=n_results, include=['documents', 'distances', 'metadatas'])
        print(f"Query: '{query}'\n")
        print('Results (lower distance = more similar):')  # Query ChromaDB
        for _i, (_doc, dist) in enumerate(zip(results['documents'][0], results['distances'][0])):
            print(f'  {_i + 1}. [{dist:.4f}] {_doc}')
        return results
    # Try it
    search_collection('Where is the kitty?')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metadata Filtering

    One of the most powerful features of vector databases is **filtered search**:

    ```python
    results = collection.query(
        query_embeddings=...,
        where={"source": "tutorial"}  # Only search documents from "tutorial" source
    )
    ```

    ### Use Cases
    - Filter by **date range** - "Find similar docs from last month"
    - Filter by **category** - "Search only in API documentation"
    - Filter by **author** - "Find related content from this author"
    - Filter by **language** - "Only search English docs"

    This combines semantic similarity with structured filtering.
    """)
    return


@app.cell
def _(collection, model):
    # Add a few more documents with different metadata
    collection.add(ids=['doc_6', 'doc_7'], documents=['Neural networks learn patterns', 'Cats are independent pets'], embeddings=model.encode(['Neural networks learn patterns', 'Cats are independent pets']).tolist(), metadatas=[{'source': 'tech_blog', 'index': 6}, {'source': 'pet_article', 'index': 7}])
    results = collection.query(query_embeddings=model.encode(['machine learning']).tolist(), n_results=3, where={'source': 'tutorial'})
    print("ML query filtered to 'tutorial' source only:")
    for _doc in results['documents'][0]:
    # Query with a filter - only from "tutorial" source
        print(f'  - {_doc}')  # Filter!
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Section 3: Document Processing

    Now we'll index **real documents** - the DBSnapper documentation. This involves:
    1. Loading markdown files from disk
    2. Chunking documents into smaller pieces
    3. Embedding and indexing all chunks

    ## Loading Documents

    We'll use Python's `pathlib` to recursively find all `.md` files and store them with metadata for source attribution.
    """)
    return


@app.cell
def _():
    from pathlib import Path
    DOCS_PATH = Path('/Users/joescharf/app/dbsnapper/docs/docs')

    def load_markdown_files(docs_path):
        """Load all markdown files from a directory."""
        documents = []
        for md_file in docs_path.rglob('*.md'):
            content = md_file.read_text(encoding='utf-8')
            documents.append({'content': content, 'path': str(md_file), 'filename': md_file.name, 'relative_path': str(md_file.relative_to(docs_path))})
        return documents
    docs = load_markdown_files(DOCS_PATH)
    print(f'Loaded {len(docs)} documents')  # Store document with metadata
    print(f'\nSample document paths:')
    for _doc in docs[:5]:
    # Load all docs
        print(f"  - {_doc['relative_path']}")
    return Path, docs


@app.cell
def _(docs):
    # Analyze document sizes
    sizes = [(_doc['relative_path'], len(_doc['content'])) for _doc in docs]
    sizes.sort(key=lambda x: x[1], reverse=True)
    print('Document sizes (characters):')
    print(f'  Largest:  {sizes[0][1]:,} chars - {sizes[0][0]}')
    print(f'  Smallest: {sizes[-1][1]:,} chars - {sizes[-1][0]}')
    print(f'  Average:  {sum((s[1] for s in sizes)) // len(sizes):,} chars')
    print(f'\nSample content from largest doc (first 500 chars):')
    largest_doc = next((d for d in docs if d['relative_path'] == sizes[0][0]))
    # Show a sample
    print(largest_doc['content'][:500])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why Chunking Matters

    Documents vary wildly in size (50 to 15,000+ characters). We need to chunk them because:

    ### Problem 1: Context Window Limits
    LLMs have token limits. If we retrieve a 15K char document, it might exceed the context window.

    ### Problem 2: Embedding Quality
    Embeddings of long texts become "blurry averages" - they represent the general topic, not specific details.

    ```
    Long document about "database snapshots, configuration, and Docker"
    → One embedding that's vaguely about all three topics
    → Poor match for specific questions
    ```

    ### Problem 3: Retrieval Precision
    Smaller chunks = more precise matches. Instead of retrieving an entire page, we get just the relevant paragraph.

    ### The Solution: Chunking with Overlap
    - Split into ~500 character chunks
    - Use 50 char overlap to preserve context at boundaries
    - Each chunk gets its own embedding
    """)
    return


@app.cell
def _(docs):
    def chunk_text(text, chunk_size=500, overlap=50):
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
    
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
        
            # Don't create tiny chunks at the end
            if len(chunk) >= overlap or start == 0:
                chunks.append(chunk)
        
            start = end - overlap  # Overlap with previous chunk
    
        return chunks

    # Test on a sample
    sample_doc = docs[0]
    sample_chunks = chunk_text(sample_doc['content'])

    print(f"Document: {sample_doc['relative_path']}")
    print(f"Original length: {len(sample_doc['content'])} chars")
    print(f"Number of chunks: {len(sample_chunks)}")
    print(f"\nFirst chunk preview:\n{sample_chunks[0][:200]}...")
    print(f"\nSecond chunk preview:\n{sample_chunks[1][:200]}...")
    return sample_chunks, sample_doc


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing Chunking Strategies

    ### Naive Fixed-Size Chunking
    Our simple implementation just cuts at character boundaries:
    - Might split mid-word or mid-sentence
    - Simple but produces awkward breaks

    ### LangChain's RecursiveCharacterTextSplitter
    Tries to split at natural boundaries in this order:
    1. `\n\n` - Paragraph breaks (best)
    2. `\n` - Line breaks
    3. `. ` - Sentence endings
    4. ` ` - Word boundaries
    5. `` - Character level (last resort)

    This produces more coherent chunks that respect document structure.
    """)
    return


@app.cell
def _(sample_chunks, sample_doc):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    _lc_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=['\n\n', '\n', '. ', ' ', ''])
    # LangChain's splitter
    lc_chunks = _lc_splitter.split_text(sample_doc['content'])
    print(f'Our chunker: {len(sample_chunks)} chunks')
    print(f'LangChain:   {len(lc_chunks)} chunks')
    print(f'\n--- Our chunk 1 ---')  # Try these in order
    print(sample_chunks[0][:300])
    print(f'\n--- LangChain chunk 1 ---')
    # Compare on the same document
    print(lc_chunks[0][:300])
    return (RecursiveCharacterTextSplitter,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Building the Chunk Index

    Now we'll process all documents into chunks with:
    - **Unique IDs** - Include file path to avoid collisions
    - **Source metadata** - Track which file each chunk came from
    """)
    return


@app.cell
def _(RecursiveCharacterTextSplitter, docs):
    _lc_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    all_chunks = []
    for _doc in docs:
        chunks = _lc_splitter.split_text(_doc['content'])
        for _i, chunk in enumerate(chunks):
            safe_id = _doc['relative_path'].replace('/', '_').replace('.md', '')
            all_chunks.append({'id': f'{safe_id}_{_i}', 'content': chunk, 'metadata': {'source': _doc['relative_path'], 'filename': _doc['filename'], 'chunk_index': _i}})
    print(f'Created {len(all_chunks)} chunks')
    return (all_chunks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Embedding and Indexing

    Now we embed all chunks and store them in ChromaDB. With 780 chunks:
    - Batch processing shows progress
    - Embeddings are computed locally (no API calls)
    - Final index ready for semantic search
    """)
    return


@app.cell
def _(all_chunks, client_1, model):
    import numpy as np
    import time
    try:
        client_1.delete_collection('dbsnapper_docs')
    except:
        pass
    docs_collection = client_1.create_collection(name='dbsnapper_docs')
    batch_size = 50
    chunk_texts = [c['content'] for c in all_chunks]
    test_texts = chunk_texts[:10]
    start = time.time()
    test_emb = model.encode(test_texts)
    elapsed = time.time() - start
    print(f'10 chunks took {elapsed:.2f} seconds')
    print(f'Estimated time for 780 chunks: {elapsed / 10 * 780:.1f} seconds')
    all_embeddings = []
    for _i in range(0, len(chunk_texts), batch_size):
        batch = chunk_texts[_i:_i + batch_size]
        print(f'Embedding batch {_i // batch_size + 1}/{(len(chunk_texts) - 1) // batch_size + 1} ({len(batch)} chunks)')
        batch_embeddings = model.encode(batch)
        all_embeddings.append(batch_embeddings)
    chunk_embeddings = np.vstack(all_embeddings)
    print(f'Done! Total embeddings: {len(chunk_embeddings)}')
    docs_collection.add(ids=[c['id'] for c in all_chunks], documents=chunk_texts, embeddings=chunk_embeddings.tolist(), metadatas=[c['metadata'] for c in all_chunks])
    print(f'Indexed {docs_collection.count()} chunks')
    return chunk_embeddings, docs_collection, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Section 4: The RAG Pipeline

    Now we have all the pieces:
    - ✅ Embeddings that capture meaning
    - ✅ ChromaDB for efficient similarity search
    - ✅ Chunked and indexed documents

    Time to connect **Retrieval** to **Generation**!

    ## Testing Our Search

    First, let's verify retrieval works on our DBSnapper docs:
    """)
    return


@app.cell
def _(docs_collection, model):
    def search_docs(query, n_results=5):
        """**** Search DBSnapper docs. ****"""
        query_embedding = model.encode([query]).tolist()
        results = docs_collection.query(query_embeddings=query_embedding, n_results=n_results, include=['documents', 'distances', 'metadatas'])
        print(f"------> Query: '{query}'\n")
        for _i, (_doc, dist, meta) in enumerate(zip(results['documents'][0], results['distances'][0], results['metadatas'][0])):
            print(f"{_i + 1}. [{dist:.3f}] {meta['source']}")
            print(f'   {_doc[:150]}...\n')
        return results
    search_docs('how do I create a snapshot')
    search_docs('What are my sharing options?')
    # Test with DBSnapper-related queries
    search_docs('What do I do with Okta?')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Adding the Generation Step

    Retrieval gives us relevant chunks, but users want **answers**, not chunks.

    We'll use the `llm` library (from datasette.io) to connect to various LLMs. Let's see what models we have available:
    """)
    return


@app.cell
def _(llm):
    # Now we connect retrieval to generation. 
    # First let's list our available models:
    for model_obj in llm.get_models():
    # List available models
        print(f'  {model_obj.model_id}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Complete RAG Function

    Here's where it all comes together:

    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                        RAG Pipeline                              │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │  User Question                                                   │
    │       │                                                          │
    │       ▼                                                          │
    │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐          │
    │  │   Embed     │───▶│   Search    │───▶│  Retrieve   │          │
    │  │   Query     │    │  ChromaDB   │    │   Chunks    │          │
    │  └─────────────┘    └─────────────┘    └─────────────┘          │
    │                                              │                   │
    │                                              ▼                   │
    │                                        ┌─────────────┐          │
    │                                        │   Build     │          │
    │                                        │   Prompt    │          │
    │                                        └─────────────┘          │
    │                                              │                   │
    │                                              ▼                   │
    │                                        ┌─────────────┐          │
    │                                        │    LLM      │          │
    │                                        │  Generate   │          │
    │                                        └─────────────┘          │
    │                                              │                   │
    │                                              ▼                   │
    │                                         Answer                   │
    │                                                                  │
    └─────────────────────────────────────────────────────────────────┘
    ```

    ### The RAG Prompt Pattern

    ```python
    prompt = f\"\"\"Answer based on the context provided.
    If the answer isn't in the context, say "I don't have enough information."

    Context:
    {retrieved_chunks}

    Question: {user_question}

    Answer:\"\"\"
    ```

    This pattern:
    1. **Grounds the LLM** in your documents
    2. **Prevents hallucination** by instructing it to stay in scope
    3. **Enables source attribution** by tracking which chunks were used
    """)
    return


@app.cell
def _(docs_collection, llm, model):
    def rag_query(question, n_chunks=5):
        """
        Complete RAG pipeline:
        1. Embed the question
        2. Retrieve relevant chunks
        3. Build prompt with context
        4. Generate answer with LLM
        """
        query_embedding = model.encode([question]).tolist()  # 1. Retrieve relevant chunks
        results = docs_collection.query(query_embeddings=query_embedding, n_results=n_chunks, include=['documents', 'metadatas', 'distances'])
        context_parts = []
        sources = []
        for _doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
            context_parts.append(f"[Source: {meta['source']}]\n{_doc}")
            sources.append(meta['source'])
        context = '\n\n---\n\n'.join(context_parts)
        prompt = f"""Answer the question based on the context provided. If the answer is not in the context, say "I don't have enough information to answer that."\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"""  # 2. Build context from retrieved chunks
        llm_model = llm.get_model('gpt-4o-mini')
        response = llm_model.prompt(prompt)
        return {'answer': response.text(), 'sources': list(set(sources)), 'chunks_used': len(context_parts)}
    _result = rag_query('How do I create a database snapshot?')
    print(f"Answer:\n{_result['answer']}\n")
    print(f"Sources: {_result['sources']}")
    print('\n' + '=' * 50 + '\n')
    _result = rag_query('What can I do with Okta?')
    print(f"Answer:\n{_result['answer']}\n")
    # Test it!
    print(f"Sources: {_result['sources']}")  # 3. Build the RAG prompt  # 4. Generate with LLM
    return (rag_query,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing the RAG Pipeline

    Let's test with various questions:
    - **In-scope questions** - Should get good answers with sources
    - **Out-of-scope questions** - Should get "I don't have enough information"

    This demonstrates that RAG keeps the LLM grounded in your documents.
    """)
    return


@app.cell
def _(rag_query):
    # Test various queries
    queries = ['What databases does DBSnapper support?', 'How do I sanitize sensitive data?', 'What is the configuration file format?', 'How do I use DBSnapper with Docker?']
    for q in queries:
        print(f'Q: {q}')
        _result = rag_query(q)
        print(f"A: {_result['answer'][:300]}...")
        print(f"Sources: {_result['sources']}\n")
        print('-' * 50 + '\n')
    q = 'What is the capital of France?'
    print(f'Q: {q}')
    _result = rag_query(q)
    # Test out-of-scope question
    print(f"Answer: {_result['answer']}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Section 5: Experimentation & Debugging

    RAG systems have many tunable parameters. Let's explore the most impactful one.

    ## Tuning Top-K (Number of Retrieved Chunks)

    The `n_chunks` parameter controls how much context the LLM receives:

    | Top-K | Pros | Cons |
    |-------|------|------|
    | **Low (3-5)** | Focused, less noise, cheaper | Might miss relevant info |
    | **High (10-20)** | Better recall, more complete | More noise, higher cost, slower |

    **Best practice**: Start with 5, adjust based on answer quality.
    """)
    return


@app.cell
def _(rag_query):
    # Experiment 1: Vary number of retrieved chunks
    def compare_top_k(question, k_values=[3, 5, 10]):
        """Compare answers with different numbers of retrieved chunks."""
        for k in k_values:
            _result = rag_query(question, n_chunks=k)
            print(f'=== top-k = {k} ===')
            print(f"Answer: {_result['answer'][:200]}...")
            print(f"Sources: {len(_result['sources'])} unique files\n")
    compare_top_k('How do I configure DBSnapper?')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Debugging Retrieval

    When answers are wrong, the problem is usually **retrieval**, not generation. This debug function shows exactly what chunks are being retrieved:

    ### What to Look For
    - **High distances** (>1.0) - Query isn't matching well, try rephrasing
    - **Wrong chunks** - Might need better chunking or more data
    - **Missing chunks** - Relevant content might not be indexed

    **Pro tip**: Always debug retrieval first before blaming the LLM!
    """)
    return


@app.cell
def _(docs_collection, model):
    # Experiment 2: Debug retrieval step
    def debug_retrieval(question, n=5):
        """Show exactly what chunks are retrieved."""
        query_embedding = model.encode([question]).tolist()
        results = docs_collection.query(query_embeddings=query_embedding, n_results=n, include=['documents', 'metadatas', 'distances'])
        print(f'Query: {question}\n')
        for _i, (_doc, meta, dist) in enumerate(zip(results['documents'][0], results['metadatas'][0], results['distances'][0])):
            print(f"--- Chunk {_i + 1} (dist: {dist:.3f}) from {meta['source']} ---")
            print(_doc[:300])
            print()
    debug_retrieval('How do I sanitize data?')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Bonus: ChromaDB Internals

    Understanding how vector databases work under the hood helps with debugging and optimization.

    ## Persistence

    So far we've used an in-memory client. For production, use `PersistentClient` to save to disk:

    ```python
    # In-memory (data lost on restart)
    client = chromadb.Client()

    # Persistent (data saved to disk)
    client = chromadb.PersistentClient(path="./chroma_db")
    ```
    """)
    return


@app.cell
def _(Path, all_chunks, chromadb, chunk_embeddings):
    # Persist In-memory ChromaDB to disk
    persist_path = Path('./chroma_db')
    persistent_client = chromadb.PersistentClient(path=str(persist_path))
    persistent_collection = persistent_client.get_or_create_collection(name='dbsnapper_docs')
    if persistent_collection.count() == 0:
    # Create a persistent client - data saved to ./chroma_db folder
        print('Collection empty - adding documents...')
        persistent_collection.add(ids=[c['id'] for c in all_chunks], documents=[c['content'] for c in all_chunks], embeddings=chunk_embeddings.tolist(), metadatas=[c['metadata'] for c in all_chunks])
        print(f'Added {persistent_collection.count()} chunks')
    # Create or get existing collection
    else:
    # Check if already populated
        print(f'Collection already has {persistent_collection.count()} chunks')  # Re-add our chunks (you have all_chunks and chunk_embeddings from before)
    return (persistent_collection,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Storage Architecture

    ChromaDB uses a hybrid storage approach:

    ```
    chroma_db/
    ├── chroma.sqlite3              # Metadata: docs, IDs, metadata as key-value
    └── <collection-uuid>/          # Per-collection folder
        ├── data_level0.bin         # Vector embeddings (HNSW index)
        ├── header.bin              # Index metadata
        ├── length.bin              # Vector dimensions
        └── link_lists.bin          # HNSW graph connections
    ```

    ### Why Two Storage Systems?

    | SQLite | Binary Files |
    |--------|--------------|
    | Document text | Raw vectors |
    | IDs and metadata | HNSW graph structure |
    | Collection configs | Optimized for math operations |
    | Easy to query/debug | Fast similarity search |

    Let's explore the SQLite structure:
    """)
    return


@app.cell
def _():
    import os

    def show_tree(path, prefix=''):
        """Show directory structure."""
        entries = sorted(os.listdir(path))
        for _i, entry in enumerate(entries):
            full_path = os.path.join(path, entry)
            is_last = _i == len(entries) - 1
            print(f"{prefix}{('└── ' if is_last else '├── ')}{entry}")
            if os.path.isdir(full_path):
                show_tree(full_path, prefix + ('    ' if is_last else '│   '))
    print('ChromaDB storage structure:')
    show_tree('./chroma_db')
    return (os,)


@app.cell
def _():
    import sqlite3
    _conn = sqlite3.connect('./chroma_db/chroma.sqlite3')
    # 1. Explore the SQLite metadata database
    _cursor = _conn.cursor()
    _cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = _cursor.fetchall()
    # What tables exist?
    print('Tables in ChromaDB:')
    for t in tables:
        print(f'  - {t[0]}')
    _conn.close()
    return (sqlite3,)


@app.cell
def _(sqlite3):
    import json
    _conn = sqlite3.connect('./chroma_db/chroma.sqlite3')
    _cursor = _conn.cursor()
    print('=== COLLECTIONS ===')
    _cursor.execute('SELECT * FROM collections LIMIT 1')
    cols = [d[0] for d in _cursor.description]
    row = _cursor.fetchone()
    for c, _v in zip(cols, row):
        print(f'  {c}: {_v}')
    print('\n=== SEGMENTS (storage backends) ===')
    _cursor.execute('SELECT * FROM segments')
    for row in _cursor.fetchall():
        print(f'  {row}')
    print('\n=== EMBEDDING METADATA (first 3) ===')
    _cursor.execute('SELECT * FROM embedding_metadata LIMIT 3')
    cols = [d[0] for d in _cursor.description]
    print(f'  Columns: {cols}')
    for row in _cursor.fetchall():
        print(f'  {row[:3]}...')
    _conn.close()
    return (json,)


@app.cell
def _(os):
    # Look at the binary files storing the vectors
    import struct
    vector_dir = './chroma_db/ce1d1f35-9254-49cc-955f-8991e137f2d2'
    data_file = os.path.join(vector_dir, 'data_level0.bin')
    file_size = os.path.getsize(data_file)
    # Check the vector storage size
    embedding_dim = 384
    bytes_per_float = 4
    print(f'Vector data file size: {file_size:,} bytes')
    print(f'Estimated vectors: ~{file_size // (embedding_dim * bytes_per_float)}')
    with open(data_file, 'rb') as f:
        f.seek(16)
        raw = f.read(40)
    # Each vector = 384 floats * 4 bytes = 1536 bytes (plus some overhead)
        floats = struct.unpack('10f', raw)
        print(f'\nFirst 10 floats from first vector:')
    # Read first few floats to see actual vector data
        print([f'{x:.4f}' for x in floats])  # Skip HNSW header, read some floats  # Skip header  # Read 10 floats
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Vector Storage (Binary Files)

    The actual vectors are stored in binary files optimized for the HNSW algorithm. Let's peek inside:
    """)
    return


@app.cell
def _(model, np, persistent_collection):
    # Get actual vectors from ChromaDB to verify storage
    sample = persistent_collection.get(ids=['requirements_0'], include=['embeddings', 'documents'])
    print('Stored embedding (first 10 values):')  # First chunk ID
    print(sample['embeddings'][0][:10])
    print(f"\nTotal embedding dimension: {len(sample['embeddings'][0])}")
    original_text = sample['documents'][0]
    fresh_embedding = model.encode([original_text])[0]
    print(f'\nFreshly encoded (first 10 values):')
    print(fresh_embedding[:10].tolist())
    match = np.allclose(sample['embeddings'][0], fresh_embedding, atol=1e-05)
    # Compare with what we'd get from encoding the same text
    # Check if they match
    print(f'\nVectors match: {match}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## HNSW: The Algorithm Behind Fast Search

    ChromaDB uses **HNSW** (Hierarchical Navigable Small World) for O(log n) similarity search.

    ### How HNSW Works

    ```
    Layer 3 (sparse):     A ─────────────────── B
                          │                     │
    Layer 2:              A ─── C ─────── D ─── B
                          │     │         │     │
    Layer 1:              A ─ C ─ E ─ F ─ D ─ G ─ B
                          │   │   │   │   │   │   │
    Layer 0 (dense):      A C E H F I D J G K B L ...
    ```

    **Search process:**
    1. Start at top layer (sparse, big jumps)
    2. Greedily move toward query vector
    3. Drop to next layer, continue
    4. At bottom layer (dense), find exact neighbors

    ### Why It's Fast

    | Vectors | Brute Force | HNSW |
    |---------|-------------|------|
    | 1,000 | 1,000 comparisons | ~30 comparisons |
    | 1,000,000 | 1,000,000 comparisons | ~20 comparisons |

    With 780 vectors, HNSW visits ~30-50 nodes instead of all 780.
    """)
    return


@app.cell
def _(json, sqlite3):
    _conn = sqlite3.connect('./chroma_db/chroma.sqlite3')
    _cursor = _conn.cursor()
    _cursor.execute("SELECT schema_str FROM collections WHERE name='dbsnapper_docs'")
    schema = json.loads(_cursor.fetchone()[0])
    _conn.close()
    hnsw_config = schema['keys']['#embedding']['float_list']['vector_index']['config']['hnsw']
    print('Your HNSW Configuration:')
    for k, _v in hnsw_config.items():
        print(f'  {k}: {_v}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Summary

    ## What We Built

    You've built a complete RAG system from scratch:

    ```
    User Question
         │
         ▼
    ┌─────────────────┐
    │ 1. EMBED        │  Text → 384D vector (Sentence Transformers)
    └─────────────────┘
         │
         ▼
    ┌─────────────────┐
    │ 2. RETRIEVE     │  Find similar chunks (ChromaDB + HNSW)
    └─────────────────┘
         │
         ▼
    ┌─────────────────┐
    │ 3. AUGMENT      │  Build prompt with context
    └─────────────────┘
         │
         ▼
    ┌─────────────────┐
    │ 4. GENERATE     │  LLM produces grounded answer
    └─────────────────┘
    ```

    ## Key Takeaways

    1. **Embeddings** capture semantic meaning - similar concepts have similar vectors
    2. **Vector databases** enable O(log n) similarity search via HNSW
    3. **Chunking** improves retrieval precision - smaller pieces, better matches
    4. **RAG prompts** ground LLMs in your data and reduce hallucination
    5. **Debug retrieval first** - most RAG problems are retrieval problems

    ## Next Steps

    ### Improve Your RAG System
    - **Better chunking**: Try semantic chunking (split by topic, not characters)
    - **Hybrid search**: Combine vector search with keyword (BM25) search
    - **Reranking**: Use a cross-encoder to reorder retrieved chunks
    - **Query expansion**: Generate multiple query variations

    ### Scale Up
    - **More documents**: Add more data sources
    - **Better embeddings**: Try larger models like `text-embedding-3-large`
    - **Production deployment**: Consider Pinecone, Weaviate, or Qdrant

    ### Advanced Techniques
    - **Agentic RAG**: Let the LLM decide what to retrieve
    - **Graph RAG**: Add knowledge graphs for relationship-aware retrieval
    - **Multi-modal**: Embed images and text together

    ---

    **Happy building!** 🚀
    """)
    return


if __name__ == "__main__":
    app.run()

