"""RAG Pipeline CLI - Index documents and query them with LLMs."""

import argparse
import sys

from rag_pipeline import config_from_env, index_documents, rag_query


def cmd_index(args):
    config = config_from_env(
        docs_path=args.docs_path,
        collection_name=args.collection,
        chroma_db_path=args.chroma_db_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    if not config.docs_path:
        print(
            "Error: --docs-path is required (or set DOCS_PATH env var)",
            file=sys.stderr,
        )
        sys.exit(1)
    index_documents(config)


def cmd_query(args):
    config = config_from_env(
        collection_name=args.collection,
        chroma_db_path=args.chroma_db_path,
        llm_model=args.model,
        n_chunks=args.n_chunks,
    )
    result = rag_query(args.question, config)
    print(result["answer"])
    print(f"\nSources: {', '.join(result['sources'])}")
    print(f"Chunks used: {result['chunks_used']}")


def main():
    parser = argparse.ArgumentParser(
        prog="rag-tutorial",
        description="RAG Pipeline - Index documents and query them with LLMs",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # index
    idx = subparsers.add_parser("index", help="Index documents into ChromaDB")
    idx.add_argument("--docs-path", help="Path to documents directory")
    idx.add_argument("--collection", help="ChromaDB collection name")
    idx.add_argument("--chroma-db-path", help="ChromaDB storage path")
    idx.add_argument("--chunk-size", type=int, help="Chunk size in characters")
    idx.add_argument("--chunk-overlap", type=int, help="Chunk overlap in characters")
    idx.set_defaults(func=cmd_index)

    # query
    qry = subparsers.add_parser("query", help="Query the RAG pipeline")
    qry.add_argument("question", help="The question to ask")
    qry.add_argument("--collection", help="ChromaDB collection name")
    qry.add_argument("--chroma-db-path", help="ChromaDB storage path")
    qry.add_argument("--model", help="LLM model name")
    qry.add_argument("--n-chunks", type=int, help="Number of chunks to retrieve")
    qry.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
