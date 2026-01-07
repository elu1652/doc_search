import argparse
import json
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

import re

from typing import List, Dict, Tuple, Any

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else",
    "to", "of", "in", "on", "for", "with", "as", "by", "at",
    "is", "are", "was", "were", "be", "been", "being",
    "it", "this", "that", "these", "those",
    "from", "into", "over", "under", "between", "about",
}

#Regex to extract lowercase alphanumeric tokens
TOKEN_RE = re.compile(r"[a-z0-9]+")

def load_index_and_meta():
    index_path = Path("backend/data/index/faiss.index")
    meta_path = Path("backend/data/index/metadata.json")

    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Index or metadata not found. Run build_index.py first.")

    index = faiss.read_index(str(index_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, meta["chunks"]

def build_doc_position_lookup(chunks: List[Dict[str, Any]]):
    """
    Builds:
    - doc_chunks[doc] = ordered list of chunks for that doc
    - pos_lookup[(doc, chunk_id)] = integer position in that list

    Ordering heuristic: sort by (page_number, chunk_id).
    If your chunk_id embeds page/chunk numbers, this will still be stable.
    """
    doc_chunks: Dict[str, List[Dict[str, Any]]] = {}

    # Group by doc_name
    for c in chunks:
        doc = c.get("doc_name")
        if doc is None:
            continue
        # Default is doc_name:[], otherwise append to existing list
        doc_chunks.setdefault(doc, []).append(c)

    # Sort each doc's chunks
    for doc, lst in doc_chunks.items():
        # Sort by page number, then by chunk_id
        lst.sort(key=lambda x: (x.get("page_number", 0), str(x.get("chunk_id", ""))))

    # Build position lookup
    pos_lookup: Dict[Tuple[str, Any], int] = {}
    for doc, lst in doc_chunks.items():
        for i, c in enumerate(lst):
            pos_lookup[(doc, c.get("chunk_id"))] = i

    return doc_chunks, pos_lookup

def stitch(
    doc_chunks: Dict[str, List[Dict[str, Any]]],
    pos_lookup: Dict[Tuple[str, Any], int],
    doc_name: str,
    center_chunk_id: Any,
    radius: int = 1
) -> Dict[str, Any]:
    """
    Stitch using position in the per-doc ordered list (works with string chunk_id).
    doc_chunks: map of doc_name -> list of chunks (ordered)
    """
    lst = doc_chunks.get(doc_name, [])
    if not lst:
        return {
            "doc_name": doc_name,
            "start_chunk_id": center_chunk_id,
            "end_chunk_id": center_chunk_id,
            "pages": [],
            "text": "",
            "stitched_from_center": center_chunk_id,
        }

    center_pos = pos_lookup.get((doc_name, center_chunk_id))
    if center_pos is None:
        # Fallback: just return the single chunk if we can find it by scanning
        for c in lst:
            if c.get("chunk_id") == center_chunk_id:
                return {
                    "doc_name": doc_name,
                    "start_chunk_id": center_chunk_id,
                    "end_chunk_id": center_chunk_id,
                    "pages": [c.get("page_number")] if c.get("page_number") is not None else [],
                    "text": c.get("text", ""),
                    "stitched_from_center": center_chunk_id,
                }

        # If we truly can't find it
        return {
            "doc_name": doc_name,
            "start_chunk_id": center_chunk_id,
            "end_chunk_id": center_chunk_id,
            "pages": [],
            "text": "",
            "stitched_from_center": center_chunk_id,
        }

    start_pos = max(0, center_pos - radius)
    end_pos = min(len(lst) - 1, center_pos + radius)

    stitched_chunks = lst[start_pos:end_pos + 1]

    stitched_text = "\n\n".join(c.get("text", "") for c in stitched_chunks).strip()
    pages = sorted({c.get("page_number") for c in stitched_chunks if c.get("page_number") is not None})

    return {
        "doc_name": doc_name,
        "start_chunk_id": stitched_chunks[0].get("chunk_id"),
        "end_chunk_id": stitched_chunks[-1].get("chunk_id"),
        "pages": pages,
        "text": stitched_text,
        "stitched_from_center": center_chunk_id,
    }


def tokenize(text: str, *, remove_stopwords: bool = True) -> List[str]:
    """
    Converts text into normalized tokens:
    - lowercase
    - alphanumeric only
    - optional stopword removal
    """
    tokens = TOKEN_RE.findall(text.lower())

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]

    return tokens

def lexical_coverage_score(query: str, passage_text: str) -> float:
    """
    Simple lexical relevance metric:

    score = |query_tokens ∩ passage_tokens| / |query_tokens|

    Measures how many query terms actually appear in the passage.
    """

    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0

    p_tokens = set(tokenize(passage_text))

    return len(q_tokens & p_tokens) / float(len(q_tokens))

def rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    alpha: float = 0.7
) -> List[Dict[str, Any]]:
    """
    Combines:
    - FAISS cosine similarity (semantic)
    - lexical coverage (keyword grounding)

    combined_score = alpha * cosine + (1 - alpha) * lexical
    """

    for c in candidates:
        lex = lexical_coverage_score(query, c.get("text", ""))
        c["lexical"] = lex

        c["score"] = (
            alpha * float(c.get("faiss_cosine", 0.0))
            + (1.0 - alpha) * lex
        )

    # Sort by final combined score
    candidates.sort(key=lambda x: x["score"], reverse=True)

    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="Natural language query")
    parser.add_argument("--k", type=int, default=5, help="Top K results")
    # Number of FAISS hits to fetch BEFORE reranking
    parser.add_argument("--fetch", type=int, default=20)

    # Number of neighboring chunks to stitch on each side
    parser.add_argument("--radius", type=int, default=1)

    # Weight between semantic vs lexical scoring
    parser.add_argument("--alpha", type=float, default=1)

    # Print debug scoring info
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()

    index, chunks = load_index_and_meta()

    doc_chunks, pos_lookup = build_doc_position_lookup(chunks)

    '''
    Debugging: print chunk ordering for a sample doc
    lst = doc_chunks.get("moore.pdf",[])
    print(f"\n--- {"moore.pdf"}: total chunks = {len(lst)} ---")
    for i, c in enumerate(lst[:10]):
        print(i, c.get("page_number"), c.get("chunk_id"))
    print("... (end) ...")
    for i, c in enumerate(lst[-10:], start=max(0, len(lst)-10)):
        print(i, c.get("page_number"), c.get("chunk_id"))
    '''

    model = SentenceTransformer(MODEL_NAME)

    q_emb = model.encode([args.query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(q_emb)

    fetch_k = max(args.fetch, args.k)

    scores, idxs = index.search(q_emb, fetch_k)

    stitched_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    for faiss_cosine, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue

        base = chunks[idx]
        doc = base["doc_name"]
        cid = base["chunk_id"]

        if doc is None:
            continue
            
        stitched = stitch(doc_chunks, pos_lookup, doc, cid, radius=args.radius)

        stitched["faiss_cosine"] = float(faiss_cosine)
        stitched["faiss_hit_idx"] = int(idx)

        key = (stitched["doc_name"], stitched["start_chunk_id"], stitched["end_chunk_id"])

        if key not in stitched_map or stitched["faiss_cosine"] > stitched_map[key]["faiss_cosine"]:
            stitched_map[key] = stitched

    candidates = list(stitched_map.values())

    candidates = rerank(args.query, candidates, alpha=args.alpha)

    print(f"\nQuery: {args.query}")
    print(f"Top {args.k} results:\n")

    for rank, c in enumerate(candidates[:args.k], start=1):
        pages = c.get("pages", [])
        preview = c["text"][:400].replace("\n", " ")

        if args.debug:
            print(
                f"{rank}. score={c['score']:.4f} | "
                f"cosine={c['faiss_cosine']:.4f} | "
                f"lexical={c['lexical']:.4f} | "
                f"{c['doc_name']} | "
                f"chunks {c['start_chunk_id']}–{c['end_chunk_id']}"
            )
        else:
            print(
                f"{rank}. score={c['score']:.4f} | "
                f"{c['doc_name']} | "
                f"chunks {c['start_chunk_id']}–{c['end_chunk_id']}"
            )

        print(f"   {preview}...\n")

if __name__ == "__main__":
    main()
