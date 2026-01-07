1. Run python backend/app/ingest_folder.py
    - Converts all raw pdfs in backend/data/raw_pdfs into chunks
2. Run python backend/app/build_index_all.py
    - Builds a FAISS index using all chunks in backend/data/chunks
    - Saves faiss.index and metadata.json in backend/data/index
