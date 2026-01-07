import sys
import json
import fitz # PyMuPDF
from pathlib import Path

def clean_text(text: str) -> str:
    """Cleans extracted text by removing extra whitespace and newlines."""
    if not text:
        return ''
    text = text.replace("\x08", " ").replace("\x0c", " ").replace("\x0b", " ")
    return " ".join(text.split())

def extract_pdf_pages(pdf_path:str) -> dict:
    """Extracts text from each page of the PDF and returns a dictionary with page numbers as keys."""
    path_obj = Path(pdf_path)

    if not path_obj.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    doc_name = path_obj.name
    extracted_pages = []

    try: 
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF file: {e}")
        sys.exit(1)
    
    total_pages = doc.page_count   

    for i,page in enumerate(doc):
        raw_text = page.get_text()
        text = clean_text(raw_text)
        
        if len(text) < 20: #Skip pages with less than 20 characters
            continue

        page_entry = {
            "doc_name": doc_name,
            "page_number": i + 1,
            "char_count": len(text),
            "text": text
        }
        extracted_pages.append(page_entry)

    doc.close()
    return{
        "doc_name": doc_name,
        "total_pages": total_pages,
        "extracted_pages_count": len(extracted_pages),
        "pages": extracted_pages
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python pdf_extract.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    data = extract_pdf_pages(pdf_path)
    print(json.dumps(data, indent=2))

    output_dir = Path("backend/data/extracted")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_filename = f"{Path(pdf_path).stem}.json"

    output_path = output_dir / output_filename
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        
    print(f"--- Saved structured data to {output_path} ---")

if __name__ == "__main__":
    main()