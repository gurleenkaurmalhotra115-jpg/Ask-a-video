# VidQuery ("Ask a Video")

[![VidQuery CI](https://github.com/gurleenkaurmalhotra115-jpg/Ask-a-video/actions/workflows/ci.yml/badge.svg)](https://github.com/gurleenkaurmalhotra115-jpg/Ask-a-video/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)
![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

> **Timestamp-Grounded Video RAG & Empirical Chunking Evaluation**  
> *Author:* Gurleen Kaur Malhotra, B.Tech IT, Maharaja Surajmal Institute of Technology (MSIT), GGSIPU, New Delhi.  
> **[Read the Manuscript / Preprint (paper.pdf)](paper.pdf)** *(unreviewed undergraduate manuscript, not peer-reviewed)*

---

## About

**VidQuery ("Ask a Video")** is a local-first Retrieval-Augmented Generation (RAG) system for long-form educational STEM lectures. Given a YouTube video URL or pre-indexed lecture, VidQuery:
1. Ingests timestamped transcripts (via YouTube captions or local Whisper ASR fallback).
2. Normalizes punctuation boundaries to reduce ASR splitting artifacts.
3. Partitions transcripts using four pluggable chunking strategies (`fixed_token`, `sentence`, `semantic`, and `time_window`).
4. Indexes dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) in local disk-mode Qdrant.
5. Guards generation with a configurable **Retrieval-Confidence Gate** (`MIN_RETRIEVAL_CONFIDENCE`) to intercept weak-match or out-of-domain queries before calling the LLM.
6. Generates citation-constrained answers via Google Gemini with an ordered fallback chain (`GEMINI_FALLBACK_MODELS`), retries, and disk caching.
7. Surfaces clickable `▶ mm:ss` buttons that seek an embedded video player to the referenced timestamp.

The repository also includes an IEEE-format manuscript (`paper.tex`, preprint, not peer-reviewed) evaluating retrieval quality under MedVidQA temporal intersection metrics across 13 full-length lectures and 156 queries.

---

## Key Research Findings

1. **Fixed-token vs. semantic chunking:** Across 13 STEM lectures (~20,000 segments) and 156 queries, semantic chunking did not outperform simple `fixed_token` partitioning while adding $O(N)$ transformer overhead.
2. **Search space expansion on long lectures:** On short lectures ($\le$35 min), `time_window` partitioning reached 23.3% Hit@1; on multi-hour lectures ($>$35 min), lexical repetition drops flat dense Hit@1 to 3–6%.
3. **Acoustic robustness:** On reverberant classroom / accented recordings (Tier C / NPTEL), top-4 recall remained at 30.0%.
4. **Negative rejection:** Closed-world prompting rejected 26/26 out-of-domain probes, though high refusal rates on answerable queries can mask upstream retrieval misses.

---

## Architecture

```
YouTube URL / ID
       │
       ▼
Transcript Ingestion (Captions API / Whisper ASR fallback)
       │
       ▼
Punctuation & Boundary Normalization (Offline JSON Cache)
       │
       ▼
Pluggable Chunking (fixed_token | sentence | semantic | time_window)
       │
       ▼
Dense Embeddings (all-MiniLM-L6-v2, 384-d cosine)
       │
       ▼
Local Vector Store (Qdrant disk mode: qdrant_data/)
       │
       ▼
Top-k Retrieval ──► Grounded Prompt ──► Gemini 3.5 Flash Lite
                                              │
                                              ▼
                                 Interactive Streamlit UI
                          (Clickable ▶ mm:ss Video Seeking)
```

---

## Project Structure

```
├── app.py                      # Main Streamlit web application (includes Benchmark tab & PDF downloads)
├── launch_demo.bat             # One-click Windows launcher (starts server & opens browser)
├── paper.pdf                   # 4-page IEEE-format manuscript PDF (preprint, not peer-reviewed)
├── paper.tex                   # IEEE-format 2-column LaTeX manuscript
├── references.bib              # BibTeX bibliography
├── FUTURE_WORK.md              # Hierarchical indexing & multimodal research roadmap
├── multimodal.py               # Visual keyframe extraction & thumbnail synchronization
├── chunking.py                 # 4 pluggable chunking algorithms & stats
├── transcript.py              # Transcript fetcher with offline cache & Whisper
├── embeddings.py               # Bi-encoder embedding generator (all-MiniLM-L6-v2)
├── vectorstore.py              # Local Qdrant vector database operations
├── llm.py                      # Grounded QA with confidence gate, fallback chain & cache
├── eval/
│   ├── corpus_meta.json        # 13-video corpus metadata across 3 tiers
│   ├── questions.csv           # 156 validated questions (130 pos + 26 neg)
│   ├── common.py               # Dataset loaders and validation schemas
│   ├── metrics.py              # MedVidQA temporal IoU & recall metrics
│   ├── evaluate.py             # 4x2 Factorial benchmark & bootstrap CIs
│   ├── eval_generation.py      # LLM judge faithfulness & negative rejection
│   └── ingest_corpus.py        # Automated corpus freezing tool
├── data/transcripts/captions/  # 13 frozen transcript JSON files
├── results/                    # Benchmark CSVs and generated IEEE LaTeX tables
│   ├── latex_table_main.tex    # Table 1: Factorial retrieval benchmark
│   ├── latex_table_tiers.tex   # Table 2 & 3: Tier and duration breakdown
│   ├── latex_table_generation.tex # Table 4: Generation faithfulness
│   ├── retrieval_summary.csv   # Aggregated retrieval metrics
│   └── generation_eval_summary.csv # Generation evaluation metrics
├── tests/                      # Automated pytest suite
├── api.py                      # FastAPI REST backend (/health, /videos/*, /benchmarks)
├── docker-compose.yml          # Full stack (FastAPI, Streamlit, Postgres, Redis)
├── .github/workflows/ci.yml    # GitHub Actions CI (verify_all.py + pytest)
├── Dockerfile                  # Production container image (Python 3.11 + ffmpeg)
├── LICENSE                     # MIT License
└── requirements.txt            # Project dependencies
```

---

## Quick Start

### Option A: Local Python Setup
Clone the repository and set up a Python 3.11 virtual environment:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root (see `.env.example`):
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODELS=gemini-2.5-flash,gemini-2.5-flash-lite
MIN_RETRIEVAL_CONFIDENCE=0.22
```

Launch the Streamlit app:
```bash
streamlit run app.py --server.port 8502
```
Open **`http://localhost:8502`** in your browser. Choose any lecture from the pre-indexed benchmark dropdown to test offline without hitting YouTube rate limits!

### Option B: Docker & Full Production Stack (FastAPI + Streamlit + Postgres + Redis)
```bash
docker compose up --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs (Swagger):** `http://localhost:8000/docs`

Or run the single-container UI image:
```bash
docker build -t vidquery .
docker run -p 8501:8501 --env-file .env vidquery
```

### Option C: Model Context Protocol (MCP) Server
VidQuery ships with a native **Model Context Protocol (MCP)** server, enabling any MCP-compliant AI agent (Claude Desktop, Cursor, Gemini CLI) to search timestamped video moments, query lectures with confidence gating, and verify citations:

```bash
python mcp_server.py
```

**Claude Desktop Configuration (`claude_desktop_config.json`):**
```json
{
  "mcpServers": {
    "vidquery": {
      "command": "python",
      "args": ["-m", "mcp_server"],
      "cwd": "/path/to/Ask-a-video",
      "env": {
        "GEMINI_API_KEY": "your_api_key_here"
      }
    }
  }
}
```

**Exposed MCP Tools:**
1. `search_video_moments(video_id, query, k=4, strategy='fixed_token', hierarchical=True)`: Semantic search returning timestamped video chunks with optional Two-Stage Hierarchical routing.
2. `ask_grounded_question(video_id, question, k=4, min_confidence=0.22, hierarchical=True)`: Confidence-gated Q&A with multi-model fallback, exact citations, and hierarchical localization.
3. `verify_citations(question, answer, chunk_texts)`: Independent verification agent checking factual grounding.

### Run Verification & Unit Tests
```bash
python verify_all.py
pytest tests/ -v
```

---

## Benchmark Reproduction

To reproduce all evaluations from the research paper:

1. **Retrieval Benchmark (Table 1, 2, 3)**:
   ```bash
   python -m eval.evaluate --k 4 --bootstrap 1000
   ```
2. **Two-Stage Hierarchical Video Retrieval Benchmark (Algorithm 1)**:
   ```bash
   python eval/eval_hierarchical.py
   ```
   *Evaluates the 90 answerable queries across 9 multi-hour lectures (>35 min) comparing flat dense search against 5-minute ($T_{\text{macro}}=300\text{s}$) macro-block routing.*

   | Retrieval Method | Hit@1 | Hit@4 | Median Boundary Error |
   | :--- | :---: | :---: | :---: |
   | Single-Stage Flat (`fixed_token`) | 5.6% | 17.8% | 1028.2s |
   | Two-Stage Hierarchical ($T=300\text{s}, M=2$) | 6.7% | 12.2% | 1035.3s |

3. **Generation Faithfulness & Negative Rejection (Table 4)**:
   ```bash
   python -m eval.eval_generation --strategy fixed_token --k 4 --samples-per-tier 10
   ```
Generated LaTeX tables and metric summaries will be saved directly into `results/`.

---

## Citation

```bibtex
@misc{malhotra2026vidquery,
  title={Evaluating Chunking Strategies and Temporal Grounding in Long-Form Educational Video RAG Under Acoustic Noise},
  author={Malhotra, Gurleen Kaur},
  note={Undergraduate manuscript / preprint (not peer-reviewed), MSIT, GGSIPU},
  year={2026}
}
```

---

## Data & License

- **Code:** Licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
- **Cached Transcripts (`data/transcripts/captions/*.json`):** Contains third-party YouTube lecture transcripts cached solely for non-commercial research and benchmark reproducibility; all rights and copyrights belong to the original video creators.
