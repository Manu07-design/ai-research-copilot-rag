#  AI Research Copilot (Local RAG with Ollama)

## Overview
A fully local Retrieval-Augmented Generation (RAG) system that answers research questions using multiple documents.

## Features
- Multi-document ingestion
- Semantic chunking with overlap
- FAISS vector similarity search
- Cross-encoder reranking
- Local LLM (Ollama)
- Citation-based answers

## Tech Stack
- Python
- FAISS
- Sentence Transformers
- Ollama (LLaMA3 / Mistral)

## Architecture
Docs → Chunk → Embed → FAISS → Retrieve → Rerank → LLM → Answer

## How to Run

```bash
pip install -r requirements.txt
python ingest.py
python main.py

## output
screenshots/
output1.png
output2.png