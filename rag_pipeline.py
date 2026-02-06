"""RAG Pipeline - A simple retrieval-augmented generation library."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pprint

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import llm


@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline."""

    docs_path: str = ""
    file_patterns: tuple[str, ...] = ("*.md", "*.txt", "*.rst")
    collection_name: str = "rag_docs"
    chunk_size: int = 500
    chunk_overlap: int = 50
    llm_model: str = "gpt-4o-mini"
    n_chunks: int = 5
    chroma_db_path: str = "./chroma_db"
    use_custom_embeddings: bool = False
    embedding_model: str = "all-MiniLM-L6-v2"
    batch_size: int = 50


def config_from_env(**overrides) -> RAGConfig:
    """Create RAGConfig from environment variables with optional overrides.

    Precedence: overrides > env vars > defaults.
    """
    load_dotenv()
    kwargs = {}
    env_map = {
        "docs_path": "DOCS_PATH",
        "collection_name": "COLLECTION_NAME",
        "chunk_size": "CHUNK_SIZE",
        "chunk_overlap": "CHUNK_OVERLAP",
        "llm_model": "LLM_MODEL",
        "n_chunks": "N_CHUNKS",
        "chroma_db_path": "CHROMA_DB_PATH",
        "use_custom_embeddings": "USE_CUSTOM_EMBEDDINGS",
        "embedding_model": "EMBEDDING_MODEL",
        "batch_size": "BATCH_SIZE",
    }
    for attr, env_var in env_map.items():
        val = os.environ.get(env_var)
        if val is not None:
            if attr in ("chunk_size", "chunk_overlap", "n_chunks", "batch_size"):
                kwargs[attr] = int(val)
            elif attr == "use_custom_embeddings":
                kwargs[attr] = val.lower() in ("true", "1", "yes")
            else:
                kwargs[attr] = val
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return RAGConfig(**kwargs)


def load_files(base_path: Path, file_patterns: tuple[str, ...]) -> list[dict]:
    """Load files matching patterns recursively from base_path."""
    documents = []
    for pattern in file_patterns:
        for filepath in base_path.rglob(pattern):
            try:
                content = filepath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError) as e:
                print(f"  Skipping {filepath}: {e}")
                continue
            if not content.strip():
                continue
            documents.append(
                {
                    "content": content,
                    "path": str(filepath),
                    "filename": filepath.name,
                    "relative_path": str(filepath.relative_to(base_path)),
                }
            )
    return documents


def chunk_documents(
    documents: list[dict], chunk_size: int, chunk_overlap: int
) -> list[dict]:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    all_chunks = []
    for doc in documents:
        chunks = splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            safe_id = doc["relative_path"].replace("/", "_").replace(".", "_")
            all_chunks.append(
                {
                    "id": f"{safe_id}_{i}",
                    "content": chunk,
                    "metadata": {
                        "source": doc["relative_path"],
                        "filename": doc["filename"],
                        "chunk_index": i,
                    },
                }
            )
    return all_chunks


def index_documents(config: RAGConfig) -> int:
    """Full indexing pipeline: load, chunk, embed, store in ChromaDB.

    Returns the number of chunks indexed.
    """
    docs_path = Path(config.docs_path)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents path not found: {docs_path}")

    # Load
    print(f"Loading files from: {docs_path}")
    docs = load_files(docs_path, config.file_patterns)
    print(f"  Found {len(docs)} documents")
    if not docs:
        raise ValueError(
            f"No files found matching {config.file_patterns} in {docs_path}"
        )

    # Chunk
    all_chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
    print(f"  Created {len(all_chunks)} chunks")

    # Index
    client = chromadb.PersistentClient(path=config.chroma_db_path)
    try:
        client.delete_collection(config.collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=config.collection_name)

    chunk_texts = [c["content"] for c in all_chunks]

    if config.use_custom_embeddings:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        from tqdm import tqdm

        print(f"  Embedding with custom model: {config.embedding_model}")
        st_model = SentenceTransformer(config.embedding_model)
        all_embeddings = []
        for i in tqdm(range(0, len(chunk_texts), config.batch_size), desc="Embedding"):
            batch = chunk_texts[i : i + config.batch_size]
            all_embeddings.append(st_model.encode(batch))
        chunk_embeddings = np.vstack(all_embeddings)
        collection.add(
            ids=[c["id"] for c in all_chunks],
            documents=chunk_texts,
            embeddings=chunk_embeddings.tolist(),
            metadatas=[c["metadata"] for c in all_chunks],
        )
    else:
        collection.add(
            ids=[c["id"] for c in all_chunks],
            documents=chunk_texts,
            metadatas=[c["metadata"] for c in all_chunks],
        )

    count = collection.count()
    print(f"  Indexed {count} chunks in collection '{config.collection_name}'")
    return count


def rag_query(question: str, config: RAGConfig) -> dict:
    """Complete RAG: retrieve chunks from ChromaDB, generate answer via LLM.

    Returns dict with keys: answer, sources, chunks_used.
    """
    client = chromadb.PersistentClient(path=config.chroma_db_path)
    collection = client.get_collection(name=config.collection_name)

    # Retrieve
    if config.use_custom_embeddings:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(config.embedding_model)
        query_embedding = st_model.encode([question]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=config.n_chunks,
            include=["documents", "metadatas", "distances"],
        )
    else:
        results = collection.query(
            query_texts=[question],
            n_results=config.n_chunks,
            include=["documents", "metadatas", "distances"],
        )

    # Build context
    context_parts, sources = [], []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        context_parts.append(f"[Source: {meta['source']}]\n{doc}")
        sources.append(meta["source"])
    context = "\n\n---\n\n".join(context_parts)

    # Generate
    prompt = f"""Answer the question based on the context provided. \
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""
    llm_model = llm.get_model(config.llm_model)
    response = llm_model.prompt(prompt)
    return {
        "answer": response.text(),
        "sources": list(set(sources)),
        "chunks_used": len(context_parts),
    }
