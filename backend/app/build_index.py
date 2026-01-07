import sys
import json
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_chunks(chunks_json_path: str):
    """Loads chunks from a JSON file."""
    p = Path(chunks_json_path)
    if not p.exists():
        print(f"File not found: {chunks_json_path}")
        sys.exit(1)

    with open(p, "r",encoding="utf-8") as f:
        data = json.load(f)
    
    chunks = data.get("chunks",[])
    if not chunks:
        print("No chunks found in file")
        sys.exit(1)

    return data["doc_name"],chunks

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Cosine similarity = inner product on normalized vectors"""
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def main():
    if len(sys.argv) < 2:
        print("Usage: python build_index.py <path_to_chunks_json>")
        sys.exit(1)

    chunks_path = sys.argv[1]
    doc_name, chunks = load_chunks(chunks_path)

    texts = [c["text"] for c in chunks]

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,  # we normalize with faiss.normalize_L2
    ).astype(np.float32)

    index = build_faiss_index(embeddings)

    out_dir = Path("backend/data/index")
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_dir / "faiss.index"
    meta_path = out_dir / "metadata.json"

    faiss.write_index(index, str(index_path))

    metadata = []
    for c in chunks:
        metadata.append({
            "doc_name": c["doc_name"],
            "page_number": c["page_number"],
            "chunk_id": c.get("chunk_id") or c.get("chunk_index"),  # support your current key
            "word_count": c["word_count"],
            "text": c["text"],
        })

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"doc_name": doc_name, "count": len(metadata), "chunks": metadata},
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nBuilt FAISS index with {index.ntotal} vectors")
    print(f"Saved index to: {index_path}")
    print(f"Saved metadata to: {meta_path}")

if __name__ == "__main__":
    main()