# VidQuery ("Ask a Video")

[![VidQuery CI](https://github.com/gurleenkaurmalhotra115-jpg/Ask-a-video/actions/workflows/ci.yml/badge.svg)](https://github.com/gurleenkaurmalhotra115-jpg/Ask-a-video/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A local-first Video RAG system for long-form STEM lectures with timestamped answers (`▶ mm:ss` video seeking) and an empirical evaluation across 13 lectures (156 queries). Includes a [6-page IEEE-format manuscript (paper.pdf)](paper.pdf) *(undergraduate preprint, not peer-reviewed)*.

## What It Does

1. Ingests timestamped transcripts (YouTube captions or local Whisper ASR) and normalizes punctuation boundaries.
2. Chunks transcripts with four strategies (`fixed_token`, `sentence`, `semantic`, `time_window`) and indexes `all-MiniLM-L6-v2` embeddings in local disk-mode Qdrant.
3. Filters weak matches before LLM calls via a Retrieval-Confidence Gate (`MIN_RETRIEVAL_CONFIDENCE`), then generates cited answers via Gemini with fallback models and disk caching.

## Key Research Findings

| Experiment | What I Measured | Key Result |
| :--- | :--- | :--- |
| **Chunking (13 lectures, 156 queries)** | `semantic` vs `fixed_token` | `semantic` did not beat `fixed_token` (6.2% vs 8.5% Hit@1) while adding $O(N)$ transformer overhead |
| **Duration / Search Space** | Short ($\le$35m) vs Long ($>$35m) | `time_window` hits 23.3% Hit@1 on short lectures; flat dense search drops to 3–6% on multi-hour lectures |
| **Acoustic Tiers (NPTEL / Tier C)** | Regional accented classroom audio | Top-4 recall stayed at 30.0% despite noisy classroom acoustics |
| **Hierarchical Retrieval (`eval_hierarchical.py`)** | 90 queries across 9 long lectures | 5-min macro-block routing lifts Hit@1 from 5.6% to 6.7% (post-hoc `fixed_token` analysis in paper: 6% → 18%) |
| **Closed-World Guardrail** | 26 negative + 30 answerable probes | Rejected 26/26 out-of-domain probes, though high refusal on answerable queries can mask retrieval misses |

## Project Structure

```
├── app.py / api.py / mcp_server.py   # Streamlit UI, FastAPI REST API, and MCP server
├── chunking.py / transcript.py       # 4 chunking strategies, caption cache, Whisper fallback
├── embeddings.py / vectorstore.py    # MiniLM embeddings + local Qdrant storage
├── llm.py / hierarchical_retriever.py # Confidence gate, Gemini fallback, 2-stage retrieval
├── eval/ & results/                  # 13-video corpus, 156 queries, eval scripts & LaTeX tables
├── tests/                            # Automated pytest suite
├── paper.tex / paper.pdf             # 6-page IEEE-format manuscript (preprint, not peer-reviewed)
└── Dockerfile / docker-compose.yml   # Container & full stack (FastAPI, Streamlit, Postgres, Redis)
```

## Quick Start

```bash
python -m venv venv
.\venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env           # Add GEMINI_API_KEY
streamlit run app.py --server.port 8502
```

- **Docker stack (Streamlit + FastAPI + Postgres + Redis):** `docker compose up --build` (UI on `:8501`, API docs on `:8000/docs`).
- **MCP Server:** `python mcp_server.py` (exposes `search_video_moments`, `ask_grounded_question`, `verify_citations`).

## Verification & Benchmark Reproduction

```bash
python verify_all.py
pytest tests/ -v

# Reproduce paper tables (writes CSVs and LaTeX tables to results/)
python -m eval.evaluate --k 4 --bootstrap 1000
python eval/eval_hierarchical.py
python -m eval.eval_generation --strategy fixed_token --k 4 --samples-per-tier 10
```

## Citation

```bibtex
@misc{malhotra2026vidquery,
  title={Evaluating Chunking Strategies and Temporal Grounding in Long-Form Educational Video RAG Under Acoustic Noise},
  author={Malhotra, Gurleen Kaur},
  note={Undergraduate manuscript / preprint (not peer-reviewed), MSIT, GGSIPU},
  year={2026}
}
```

## Data & License

- **Code:** Licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Cached Transcripts (`data/transcripts/captions/*.json`):** Contains third-party YouTube lecture transcripts cached solely for non-commercial research and benchmark reproducibility; all rights remain with the original creators.
