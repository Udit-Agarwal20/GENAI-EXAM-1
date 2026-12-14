# NovaPay — Corporate HR, Compensation & Benefits Policy Assistant

A grounded Retrieval-Augmented Generation (RAG) assistant built for answering employee policy questions exclusively from the 50-page `novapay_global_hr_manual_50p.pdf` manual.

## Project Structure

```text
novapay-hr-assistant/
├── novapay_global_hr_manual_50p.pdf
├── ingest.py
├── rag.py
├── evaluate.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── assessment_results.json
└── chroma_db/
```

## Architecture Overview

1. **PDF Ingestion & Page-Aware Chunking (`ingest.py`)**
   - Extracts text from all 50 pages using `pypdf.PdfReader`, preserving 1-based page numbers.
   - Normalizes whitespace and merges standalone policy/section headings with their following paragraph so headings are never separated from their associated policy details.
   - Splits each page independently (never combining different pages into a single chunk) using recursive paragraph/sentence/word boundaries (~950 characters per chunk, 150-character word-aligned overlap).
   - Assigns deterministic metadata to every chunk: `source`, `page`, and `chunk_id`.
   - Computes a SHA-256 fingerprint of the PDF and indexing configuration (`./chroma_db/index_manifest.json`) so subsequent runs reuse the persisted ChromaDB collection without re-embedding.

2. **Hybrid Retrieval & Strict Grounding (`rag.py`)**
   - Uses ChromaDB `PersistentClient` (`./chroma_db`) with ChromaDB's default local embedding model (`all-MiniLM-L6-v2` via ONNX) for both documents and queries.
   - Retrieves the top 10 semantic candidates and applies general-purpose lexical reranking (`0.75 * semantic + 0.25 * lexical`).
   - Enforces a strict grounding system prompt and structured JSON output (`supported`, `answer`, `supporting_chunks` with verbatim quotes), retrying once if malformed JSON is returned.
   - Validates every quoted evidence snippet against the retrieved chunks (allowing whitespace normalization) and derives final `sources` page numbers strictly from verified chunk metadata.
   - Returns `{"answer": "[not found]", "sources": []}` whenever evidence is missing or fails validation, while raising `RAGTechnicalError` for configuration, database, or LLM API failures.

3. **Evaluation & UI (`evaluate.py`, `app.py`)**
   - `evaluate.py` runs all five mandatory assessment questions through `rag.answer()` and saves real outputs to `assessment_results.json`.
   - `app.py` provides a corporate navy-blue and white Streamlit interface with database readiness status, clickable suggested questions, source page badges, and expandable verified evidence.

## Setup & Execution

### 1. Create Virtual Environment & Install Dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set your LLM provider details:

```bash
cp .env.example .env
```

Example for local Ollama (`gemma4:e2b`):

```env
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4:e2b
EMBEDDING_PROVIDER=chromadb_default
PDF_PATH=novapay_global_hr_manual_50p.pdf
CHROMA_DB_DIR=./chroma_db
CHROMA_COLLECTION=novapay_hr_policy
```

### 3. Ingest PDF into Persistent ChromaDB

```bash
.venv/bin/python ingest.py
```

### 4. Run Mandatory Assessment Evaluation

```bash
.venv/bin/python evaluate.py
```

### 5. Launch Streamlit Interface

```bash
.venv/bin/streamlit run app.py
```

## Assessment Results (`assessment_results.json`)

- **Q1:** *What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?*
  - **Answer:** Full-time Band-3 and above engineers receive equity grants under the NovaPay 2026 ESOP Plan. All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.
  - **Sources:** `[11]`

- **Q2:** *Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`

- **Q3:** *What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?*
  - **Answer:** `$350 USD per night (excluding local occupancy taxes)`
  - **Sources:** `[27]`

- **Q4:** *How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?*
  - **Answer:** `6 weeks (30 working days) of 100% paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement.`
  - **Sources:** `[39]`

- **Q5:** *What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`

