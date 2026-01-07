import sys
import json
from pathlib import Path

def chunk_words(words, chunk_size=350, overlap=50):
    """Chunks a list of words into overlapping chunks."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    
    step = chunk_size - overlap
    chunks = []
    start = 0

    while start < len(words):
        end = start+chunk_size
        chunk = words[start:end]
        if len(chunk) < 20:
            break
        chunks.append(chunk)
        start += step

    return chunks

def make_chunk_id(doc_stem: str, page_number: int, chunk_index: int) -> str:
    """Generates a unique chunk ID based on document stem, page number, and chunk index."""
    return f"{doc_stem}_p{page_number:04d}_c{chunk_index:04d}"

def extract_to_chunk(extraced_json_path: str, chunk_size=350, overlap=50) -> dict:
    """Reads extracted JSON and creates chunks from the text."""
    path_obj = Path(extraced_json_path)
    if not path_obj.exists():
        print(f"File not found: {extraced_json_path}")
        sys.exit(1)

    with open(path_obj, "r", encoding="utf-8") as f:
        data = json.load(f)

    doc_name = data["doc_name"]
    doc_stem = Path(doc_name).stem

    all_chunks = []

    for page in data.get("pages",[]):
        page_number = page["page_number"]
        text = page["text"]
        words = text.split()

        page_chunks = chunk_words(words, chunk_size, overlap)

        for idx, chunk_word_list in enumerate(page_chunks):
            chunk_text = " ".join(chunk_word_list)
            all_chunks.append({
                "doc_name": doc_name,
                "page_number": page_number,
                "chunk_id": make_chunk_id(doc_stem, page_number, idx),
                "word_count": len(chunk_word_list),
                "text": chunk_text
            })

    return {
        "doc_name": doc_name,
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "total_chunks": len(all_chunks),
        "chunks": all_chunks
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python chunker.py <path_to_extracted_json>")
        sys.exit(1)

    extracted_path = sys.argv[1]
    result = extract_to_chunk(extracted_path, chunk_size=350, overlap=50)

    # Save
    out_dir = Path("backend/data/chunks")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{Path(extracted_path).stem}.chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Doc: {result['doc_name']}")
    print(f"Total chunks: {result['total_chunks']}")
    print(f"Saved chunks to: {out_path}")

    # Preview
    if result["chunks"]:
        first = result["chunks"][0]
        print("\n--- First chunk preview ---")
        print(f"Page: {first['page_number']} | Words: {first['word_count']} | ID: {first['chunk_id']}")
        print(first["text"][:300])

if __name__ == "__main__":
    main()