from pathlib import Path    
import subprocess
import sys

RAW_DIR = Path("backend/data/raw_pdfs")
EXTRACTED_DIR = Path("backend/data/extracted")
EXTRACT_SCRIPT = Path("backend/app/pdf_extract.py")
CHUNKER_SCRIPT = Path("backend/app/chunker.py")

def run(cmd):
    print("\n>", " ".join(str(x) for x in cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)

def main():
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {RAW_DIR}")
        sys.exit(1)

    for pdf in pdfs:
        run([sys.executable, str(EXTRACT_SCRIPT), str(pdf)])

    extracted_jsons = sorted(EXTRACTED_DIR.glob("*.json"))
    for extracted_json in extracted_jsons:
        run([sys.executable, str(CHUNKER_SCRIPT), str(extracted_json)])

    print("\nIngestion complete.")


if __name__ == "__main__":
    main()