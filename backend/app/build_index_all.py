import json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNKS_DIR = Path("backend/data/chunks")
INDEX_DIR = Path("backend/data/index")

def load_all_chunks():
    """Loads all chunk JSON files from the extracted directory."""
    chunk_files = sorted(CHUNKS_DIR.glob("*.json"))
    if not chunk_files:
        raise FileNotFoundError(f"No .chunks.json files found in {CHUNKS_DIR}")
    
    all_chunks = []
    for chunk_file in chunk_files:
        with open(chunk_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        chunks = data.get("chunks", [])
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No chunks found in any chunk files.")
    
    return all_chunks, chunk_files


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:  
    '''
    Cosine similarity = inner product on normalized vectors
    Closer angles between vectors, higher the inner product
    Higher inner product means more similar
    '''
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    chunks,files = load_all_chunks()
    texts = [c["text"] for c in chunks]

    print(f"Found {len(files)} chunk files")
    print(f"Total chunks: {len(chunks)}")
    print(f"Loading model: {MODEL_NAME}")
    
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding chunks...")
    '''
    Get a (n,d) numpy array of float32, n = number of chunks, d = embedding dimension (384 for all-MiniLM-L6-v2)
    Where training occurs, each row is a chunk and an associated vector of d dimensions
    '''
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)

    '''
    Embeddings passed to faiss to build index, storing the vectors and allowing fast nearest neighbor search
    Each vector corresponds to a chunk, and faiss builds an index to allow fast similarity searches
    '''
    index = build_faiss_index(embeddings)

    index_path = INDEX_DIR / "faiss.index"
    meta_path = INDEX_DIR / "metadata.json"

    faiss.write_index(index, str(index_path))

    metadata = []
    for c in chunks:
        metadata.append({
            "doc_name": c["doc_name"],
            "page_number": c["page_number"],
            "chunk_id": c["chunk_id"],
            "word_count": c["word_count"],
            "text": c["text"],
        })

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"count": len(metadata), "chunks": metadata},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nBuilt FAISS index with {index.ntotal} vectors")
    print(f"Saved index to: {index_path}")
    print(f"Saved metadata to: {meta_path}")

if __name__ == "__main__":
    main()