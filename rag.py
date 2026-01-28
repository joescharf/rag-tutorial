# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.19.6",
#     "pyzmq>=27.1.0",
# ]
# ///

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
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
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
    ### When NOT to Use RAG

    RAG isn't always the answer. Consider alternatives when:

    | Situation | Why RAG Might Not Fit | Alternative |
    |-----------|----------------------|-------------|
    | **Data fits in context** | If your entire knowledge base is <50K tokens, just include it all in the prompt | Long-context prompting |
    | **Real-time data needed** | RAG retrieves from a static index; can't handle live data | API calls, function calling |
    | **High accuracy required** | Retrieval can miss relevant info; generation can still hallucinate | Structured queries, traditional search |
    | **Simple keyword matching** | Semantic search adds complexity; sometimes `ctrl+F` is enough | Full-text search (BM25, Elasticsearch) |
    | **Highly structured data** | Tables, databases with clear schemas | SQL queries, GraphQL |

    **RAG shines when:**
    - Knowledge base is too large for context window
    - Questions require synthesizing information from multiple sources
    - You need grounded responses with source attribution
    - Data changes frequently but not in real-time
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    First, load environment variables from `.env` file. Create a `.env` file in this directory with:
    ```
    OPENAI_API_KEY=sk-your-key-here
    DOCS_PATH=/path/to/your/markdown/docs  # Optional: defaults to ./sample_docs
    ```
    """)
    return


@app.cell
def _():
    import os
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv()  # Load environment variables from .env file

    # Configure your documents path here or via DOCS_PATH environment variable
    DOCS_PATH = Path(os.environ.get("DOCS_PATH", "./sample_docs"))

    print(f"DOCS_PATH: {DOCS_PATH}")
    if not DOCS_PATH.exists():
        print(f"  ⚠️  Path does not exist yet. Create it or set DOCS_PATH in .env")
    return DOCS_PATH, Path, os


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
    """)
    return


@app.cell
def _():
    import llm
    embedding_string = 'Embeddings are fun!'
    embedding_model = llm.get_embedding_model('3-small')
    _vector = embedding_model.embed(embedding_string)
    print('Dimensions:', len(_vector))
    print(_vector[:100])
    return embedding_string, llm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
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
    """)
    return


@app.cell
def _(embedding_string):
    from openai import OpenAI
    client = OpenAI()
    response = client.embeddings.create(model='text-embedding-3-small', input=embedding_string)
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

    ```mermaid
    flowchart TB
        Q[/"User Question:<br/>How do I create a snapshot?"/]

        E["EMBEDDING MODEL<br/>22M params"]
        E_note["Converts question to vector"]

        VS[("Vector Search")]

        F["FOUNDATION MODEL<br/>7B-70B params"]
        F_note["Uses chunks to generate answer"]

        A[/"Answer:<br/>To create a snapshot, use the snapshot command"/]

        Q --> E
        E -.- E_note
        E --> VS
        VS --> F
        F -.- F_note
        F --> A

        style E fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
        style F fill:#bbdefb,stroke:#1565c0,stroke-width:2px,color:#0d47a1
        style Q fill:#fff,stroke:#333,stroke-width:1px,color:#333
        style A fill:#fff,stroke:#333,stroke-width:1px,color:#333
        style VS fill:#fff,stroke:#333,stroke-width:1px,color:#333
        style E_note fill:none,stroke:none,color:#2e7d32
        style F_note fill:none,stroke:none,color:#1565c0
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

    $$\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \times \|\mathbf{B}\|}$$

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
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Arc
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4))

    def plot_vectors_with_angle(ax, v1, v2, title, color1='steelblue', color2='coral'):
        """Plot two vectors and show the angle between them."""
        cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle_rad = np.arccos(np.clip(cos_sim, -1, 1))  # Calculate cosine similarity
        angle_deg = np.degrees(angle_rad)
        ax.annotate('', xy=v1, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=color1, lw=2.5))
        ax.annotate('', xy=v2, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=color2, lw=2.5))
        arc_radius = 0.3
        angle1 = np.degrees(np.arctan2(v1[1], v1[0]))  # Plot vectors as arrows from origin
        angle2 = np.degrees(np.arctan2(v2[1], v2[0]))
        if angle1 > angle2:
            angle1, angle2 = (angle2, angle1)
        arc = Arc((0, 0), arc_radius * 2, arc_radius * 2, angle=0, theta1=angle1, theta2=angle2, color='gray', lw=1.5)
        ax.add_patch(arc)
        mid_angle = np.radians((angle1 + angle2) / 2)  # Draw angle arc
        ax.text(0.45 * np.cos(mid_angle), 0.45 * np.sin(mid_angle), 'θ', fontsize=14, ha='center', va='center')
        ax.text(v1[0] + 0.05, v1[1] + 0.08, 'A', fontsize=12, color=color1, fontweight='bold')
        ax.text(v2[0] + 0.05, v2[1] + 0.08, 'B', fontsize=12, color=color2, fontweight='bold')
        ax.set_xlim(-0.2, 1.3)
        ax.set_ylim(-0.2, 1.3)
        ax.set_aspect('equal')
        ax.axhline(y=0, color='lightgray', lw=0.5)
        ax.axvline(x=0, color='lightgray', lw=0.5)
        ax.set_title(f'{title}\ncos(θ) = {cos_sim:.2f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Dimension 1')  # Label the angle
        ax.set_ylabel('Dimension 2')
    v1 = np.array([1.0, 0.8])
    v2 = np.array([0.9, 0.95])
    plot_vectors_with_angle(_axes[0], v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2), 'Similar (small θ)')
    v1 = np.array([1.0, 0.3])  # Labels for vectors
    v2 = np.array([0.4, 1.0])
    plot_vectors_with_angle(_axes[1], v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2), 'Somewhat related')
    v1 = np.array([1.0, 0.1])
    v2 = np.array([0.1, 1.0])
    plot_vectors_with_angle(_axes[2], v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2), 'Unrelated (θ ≈ 90°)')
    plt.suptitle('Cosine Similarity: Measuring the Angle Between Vectors', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
    print('Key insight: Cosine similarity measures the ANGLE, not the magnitude.')
    print('• Parallel vectors (θ=0°) → cos(θ)=1.0 (identical direction)')
    print('• Perpendicular vectors (θ=90°) → cos(θ)=0.0 (unrelated)')
    # Example 1: Very similar vectors (small angle)
    # Example 2: Somewhat related (medium angle)  
    # Example 3: Unrelated (large angle, ~90 degrees)
    print('• Opposite vectors (θ=180°) → cos(θ)=-1.0 (opposite meaning)')
    return np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Scaling to N Dimensions

    The 2D visualization above is intuitive, but our embeddings live in **384 dimensions**. How does cosine similarity work in such high-dimensional spaces?

    #### The Math Generalizes Perfectly

    The formula remains the same regardless of dimensions:

    $$\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \times \|\mathbf{B}\|} = \frac{a_1b_1 + a_2b_2 + \ldots + a_nb_n}{\sqrt{a_1^2 + a_2^2 + \ldots + a_n^2} \times \sqrt{b_1^2 + b_2^2 + \ldots + b_n^2}}$$

    | Dimensions | Dot Product | Magnitude |
    |------------|-------------|-----------|
    | 2D | $a_1b_1 + a_2b_2$ | $\sqrt{a_1^2 + a_2^2}$ |
    | 3D | $a_1b_1 + a_2b_2 + a_3b_3$ | $\sqrt{a_1^2 + a_2^2 + a_3^2}$ |
    | 384D | $\sum_i a_i b_i$ | $\sqrt{\sum_i a_i^2}$ |

    #### Why High Dimensions Are Powerful

    In 2D, you can only encode limited relationships. In 384D:
    - Each dimension can capture a different aspect of meaning
    - "cat" might be high on dimensions for [furry, pet, small, mammal, ...]
    - "database" might be high on dimensions for [technical, storage, digital, ...]
    - The angle between them reflects how many semantic features they share

    #### The Curse of Dimensionality (and why it's okay)

    In very high dimensions, random vectors tend to be nearly orthogonal ($\cos \approx 0$). This is actually helpful for embeddings:
    - Unrelated concepts naturally spread out
    - Similar concepts must actively "align" across many dimensions to achieve high similarity
    - This makes similarity scores more meaningful
    """)
    return


@app.cell
def _(model, np):
    # Demonstrate cosine similarity across dimensions with real embeddings

    # Get embeddings for semantically similar and dissimilar sentences
    similar_pair = ["The cat sat on the mat", "A kitten rested on the rug"]
    dissimilar_pair = ["The cat sat on the mat", "Python is a programming language"]

    emb_similar = model.encode(similar_pair)
    emb_dissimilar = model.encode(dissimilar_pair)

    def cosine_sim_manual(a, b):
        """Calculate cosine similarity step by step."""
        dot_product = np.dot(a, b)
        magnitude_a = np.linalg.norm(a)
        magnitude_b = np.linalg.norm(b)
        return dot_product / (magnitude_a * magnitude_b)

    def analyze_similarity(emb1, emb2, label1, label2):
        """Show how cosine similarity converges as dimensions increase."""
        # Full 384D similarity
        full_sim = cosine_sim_manual(emb1, emb2)

        # Show similarity using only first N dimensions
        dims_to_test = [2, 10, 50, 100, 200, 384]

        print(f"Comparing: '{label1}' vs '{label2}'")
        print(f"{'─' * 65}")
        print(f"{'Dimensions':<12} {'Cosine Sim':<14} {'Δ from Final':<14} {'Converged?':<12}")
        print(f"{'─' * 65}")

        for d in dims_to_test:
            partial_sim = cosine_sim_manual(emb1[:d], emb2[:d])
            delta = partial_sim - full_sim
            converged = "✓" if abs(delta) < 0.05 else ""
            marker = " ← final" if d == 384 else ""
            print(f"{d:<12} {partial_sim:<14.4f} {delta:>+13.4f}  {converged:<6}{marker}")

        return full_sim

    print("=" * 65)
    print("SIMILAR SENTENCES")
    print("=" * 65)
    sim1 = analyze_similarity(emb_similar[0], emb_similar[1], 
                              similar_pair[0], similar_pair[1])

    print("\n" + "=" * 65)
    print("DISSIMILAR SENTENCES")
    print("=" * 65)
    sim2 = analyze_similarity(emb_dissimilar[0], emb_dissimilar[1],
                              dissimilar_pair[0], dissimilar_pair[1])

    print(f"\n{'─' * 65}")
    print(f"Summary: Similar pair = {sim1:.4f}, Dissimilar pair = {sim2:.4f}")
    print(f"The gap ({sim1 - sim2:.4f}) shows how well embeddings separate meaning!")
    print(f"\nKey insight: With few dimensions, similarity is unstable.")
    print(f"As dimensions increase, the value converges to the true similarity.")
    return cosine_sim_manual, emb_dissimilar, emb_similar


@app.cell
def _(cosine_sim_manual, emb_dissimilar, emb_similar, plt):
    # Visualize how similarity stabilizes as dimensions increase
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))
    dims = list(range(1, 385))
    sim_similar = [cosine_sim_manual(emb_similar[0][:d], emb_similar[1][:d]) for d in dims]
    # Calculate similarity at each dimension count
    sim_dissimilar = [cosine_sim_manual(emb_dissimilar[0][:d], emb_dissimilar[1][:d]) for d in dims]
    ax1 = _axes[0]
    ax1.plot(dims, sim_similar, label='"cat on mat" vs "kitten on rug"', color='forestgreen', lw=2)
    ax1.plot(dims, sim_dissimilar, label='"cat on mat" vs "Python language"', color='crimson', lw=2)
    # Left plot: Similarity vs Dimensions
    ax1.axhline(y=sim_similar[-1], color='forestgreen', linestyle='--', alpha=0.5)
    ax1.axhline(y=sim_dissimilar[-1], color='crimson', linestyle='--', alpha=0.5)
    ax1.fill_between(dims, sim_similar, sim_dissimilar, alpha=0.1, color='gray')
    ax1.set_xlabel('Number of Dimensions Used', fontsize=11)
    ax1.set_ylabel('Cosine Similarity', fontsize=11)
    ax1.set_title('Similarity Stabilizes as Dimensions Increase', fontsize=12, fontweight='bold')
    ax1.legend(loc='right', fontsize=9)
    ax1.set_xlim(1, 384)
    ax1.set_ylim(-0.2, 1.0)
    ax1.grid(True, alpha=0.3)
    ax1.annotate('Gap = semantic\ndifference', xy=(300, (sim_similar[-1] + sim_dissimilar[-1]) / 2), fontsize=10, ha='center', color='gray')
    ax2 = _axes[1]
    contrib_similar = emb_similar[0] * emb_similar[1]
    contrib_dissimilar = emb_dissimilar[0] * emb_dissimilar[1]
    # Add annotation
    n_show = 50
    x = range(n_show)
    width = 0.35
    # Right plot: Distribution of dimension contributions
    ax2.bar([_i - width / 2 for _i in x], contrib_similar[:n_show], width, label='Similar pair', color='forestgreen', alpha=0.7)
    ax2.bar([_i + width / 2 for _i in x], contrib_dissimilar[:n_show], width, label='Dissimilar pair', color='crimson', alpha=0.7)
    # Calculate per-dimension contribution to dot product
    ax2.axhline(y=0, color='black', lw=0.5)
    ax2.set_xlabel('Dimension Index', fontsize=11)
    ax2.set_ylabel('Contribution to Dot Product (aᵢ × bᵢ)', fontsize=11)
    # Show first 50 dimensions for readability
    ax2.set_title('Per-Dimension Contributions (first 50 dims)', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.set_xlim(-1, n_show)
    ax2.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()
    print('Left: Similarity converges as more dimensions contribute to the calculation.')
    print('Right: Each dimension adds/subtracts from the total - similar sentences align on more dimensions.')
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
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=3, min_dist=0.1)
    # Reduce 384 dimensions → 2 dimensions
    embeddings_2d = reducer.fit_transform(embeddings)
    _fig = px.scatter(x=embeddings_2d[:, 0], y=embeddings_2d[:, 1], text=sentences, title='Sentence Embeddings in 2D Space')
    _fig.update_traces(textposition='top center', marker=dict(size=12))
    # Create interactive plot
    _fig.update_layout(height=500, showlegend=False)
    _fig.show()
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
def _(DOCS_PATH):
    # DOCS_PATH was configured in Setup section above
    if not DOCS_PATH.exists():
        raise FileNotFoundError(f'Documents path not found: {DOCS_PATH}\nPlease either:\n  1. Set DOCS_PATH in your .env file\n  2. Create a ./sample_docs folder with some .md files\n  3. Update DOCS_PATH in the Setup cell')

    def load_markdown_files(docs_path):
        """Load all markdown files from a directory."""
        documents = []
        for md_file in docs_path.rglob('*.md'):
            content = md_file.read_text(encoding='utf-8')
            documents.append({'content': content, 'path': str(md_file), 'filename': md_file.name, 'relative_path': str(md_file.relative_to(docs_path))})
        return documents
    docs = load_markdown_files(DOCS_PATH)
    print(f'Loaded {len(docs)} documents from: {DOCS_PATH}')
    print(f'\nSample document paths:')
    for _doc in docs[:5]:
    # Load all docs
        print(f"  - {_doc['relative_path']}")  # Store document with metadata
    return (docs,)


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

    We'll use **~500 characters** with **50 character overlap**. Here's why:

    | Parameter | Value | Rationale |
    |-----------|-------|-----------|
    | **Chunk size** | 500 chars | ~100-125 tokens. Small enough for precise retrieval, large enough to contain a complete thought. Most embedding models were trained on passages of similar length. |
    | **Overlap** | 50 chars | ~10% overlap preserves context at boundaries. Prevents cutting off important information mid-sentence. |

    **Tuning guidelines:**
    - **Smaller chunks (200-300)**: Better for Q&A with specific facts, worse for complex topics
    - **Larger chunks (800-1000)**: Better context, but "blurrier" embeddings and lower precision
    - **More overlap (100+)**: Safer for preserving context, but creates more chunks to store/search

    There's no universal "right" answer - these values work well for documentation. For code, legal docs, or scientific papers, you might need different strategies.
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
    ### Aside: Understanding Tokens vs Characters

    We've been chunking by characters, but LLMs think in **tokens**. Why does this matter?

    ```
    "Hello, world!"
    → Characters: 13
    → Tokens: 4 (["Hello", ",", " world", "!"])
    ```

    **Rule of thumb**: 1 token ≈ 4 characters (for English text)

    So our 500-character chunks are roughly **100-125 tokens** - a reasonable size for most embedding models and well under context limits.

    **When token counting matters:**
    - Building prompts that approach context limits
    - Cost estimation (API charges per token)
    - Ensuring retrieved context fits in the LLM's window

    ```python
    # Example: Count tokens with tiktoken (OpenAI's tokenizer)
    # pip install tiktoken
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4")
    tokens = enc.encode("Your text here")
    print(f"Token count: {len(tokens)}")
    ```

    For this tutorial, character-based chunking is simpler and works fine. Production systems often use token-based chunking for precision.
    """)
    return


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
def _(all_chunks, client_1, model, np):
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
    return chunk_embeddings, docs_collection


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
        """Search DBSnapper docs using semantic similarity."""
        query_embedding = model.encode([query]).tolist()
        results = docs_collection.query(query_embeddings=query_embedding, n_results=n_results, include=['documents', 'distances', 'metadatas'])
        print(f"Query: '{query}'\n")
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

    ```mermaid
    flowchart TB
        Q["User Question"]

        E["Embed Query"]
        S["Search ChromaDB"]
        R["Retrieve Chunks"]

        B["Build Prompt"]
        L["LLM Generate"]

        A["Answer"]

        Q --> E
        E --> S
        S --> R
        R --> B
        B --> L
        L --> A

        style Q fill:#fff,stroke:#333,color:#333
        style E fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
        style S fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
        style R fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
        style B fill:#bbdefb,stroke:#1565c0,color:#0d47a1
        style L fill:#bbdefb,stroke:#1565c0,color:#0d47a1
        style A fill:#fff,stroke:#333,color:#333
    ```

    **Green = Retrieval** | **Blue = Generation**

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
    ## Evaluating RAG Quality

    Debugging individual queries is useful, but how do you know if your RAG system is actually *good*? You need systematic evaluation.

    ### The Two Components to Evaluate

    | Component | Question | Metrics |
    |-----------|----------|---------|
    | **Retrieval** | Did we find the right chunks? | Precision@k, Recall@k, MRR |
    | **Generation** | Did the LLM give a correct answer? | Manual review, LLM-as-judge |

    ### Simple Retrieval Evaluation

    Create a test set of questions with known relevant documents:

    ```python
    # Example test set
    test_cases = [
        {
            "question": "How do I create a snapshot?",
            "relevant_sources": ["snapshots/create.md", "getting-started.md"]
        },
        {
            "question": "What databases are supported?",
            "relevant_sources": ["configuration/databases.md"]
        }
    ]

    def evaluate_retrieval(test_cases, n_results=5):
        \"\"\"Calculate what percentage of relevant docs we retrieve.\"\"\"
        hits = 0
        total = 0

        for case in test_cases:
            results = docs_collection.query(
                query_embeddings=model.encode([case["question"]]).tolist(),
                n_results=n_results,
                include=["metadatas"]
            )
            retrieved = [m["source"] for m in results["metadatas"][0]]

            for relevant in case["relevant_sources"]:
                total += 1
                if any(relevant in r for r in retrieved):
                    hits += 1

        return hits / total if total > 0 else 0

    # recall = evaluate_retrieval(test_cases)
    # print(f"Recall@5: {recall:.1%}")
    ```

    ### Key Metrics Explained

    - **Recall@k**: Of all relevant docs, what fraction did we retrieve in the top k?
    - **Precision@k**: Of the k docs retrieved, what fraction were relevant?
    - **MRR (Mean Reciprocal Rank)**: How high did the first relevant doc appear? (1/rank, averaged)

    **Start simple**: Even checking 10-20 test cases manually can reveal major issues. Scale up evaluation as your system matures.
    """)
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
def _(os):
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
    return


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
    chroma_path = './chroma_db'
    collection_dirs = [d for d in os.listdir(chroma_path) if os.path.isdir(os.path.join(chroma_path, d)) and d != '__pycache__']
    if not collection_dirs:
    # Find the collection directory dynamically (it's a UUID)
        print('No collection directories found. Run the persistence cell first.')
    else:
        vector_dir = os.path.join(chroma_path, collection_dirs[0])
        data_file = os.path.join(vector_dir, 'data_level0.bin')
        if os.path.exists(data_file):
            file_size = os.path.getsize(data_file)
            embedding_dim = 384
            bytes_per_float = 4
            print(f'Collection directory: {collection_dirs[0]}')
            print(f'Vector data file size: {file_size:,} bytes')
            print(f'Estimated vectors: ~{file_size // (embedding_dim * bytes_per_float)}')
            with open(data_file, 'rb') as f:
                f.seek(16)
                raw = f.read(40)
                floats = struct.unpack('10f', raw)
                print(f'\nFirst 10 floats from first vector:')
                print([f'{x:.4f}' for x in floats])  # Each vector = 384 floats * 4 bytes = 1536 bytes (plus some overhead)
        else:
            print(f'Vector data file not found at: {data_file}')  # Read first few floats to see actual vector data  # Skip HNSW header, read some floats  # Skip header  # Read 10 floats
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

    ```mermaid
    flowchart TB
        Q["User Question"]
        E["1. EMBED — Text to 384D vector"]
        R["2. RETRIEVE — Find similar chunks via HNSW"]
        A["3. AUGMENT — Build prompt with context"]
        G["4. GENERATE — LLM produces answer"]

        Q --> E --> R --> A --> G

        style E fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
        style R fill:#bbdefb,stroke:#1565c0,color:#0d47a1
        style A fill:#fff3e0,stroke:#e65100,color:#bf360c
        style G fill:#e1bee7,stroke:#7b1fa2,color:#4a148c
        style Q fill:#fff,stroke:#333,color:#333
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

    **Happy building!**
    """)
    return


if __name__ == "__main__":
    app.run()
