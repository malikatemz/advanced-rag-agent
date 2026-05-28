# 🤖 Advanced RAG Agent

Production-grade Retrieval-Augmented Generation (RAG) pipeline with an agentic query loop.
Ingest documents, build a vector index, and query with multi-hop reasoning.

## Features
- Ingest PDFs, text files, and web URLs into a local vector store
- Semantic search with re-ranking
- Agentic loop: agent decides when to search, when it has enough context
- Citation tracking — every answer cites its sources
- CLI + optional FastAPI server

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
```

## Usage
```bash
# Ingest documents
python ingest.py --source docs/ --type directory
python ingest.py --source https://example.com/report.pdf --type url

# Query the agent
python agent.py --query "What are the key risk factors mentioned?"

# Start API server
uvicorn api:app --reload
```

## Architecture
```
Documents → Chunking → Embeddings → ChromaDB
                                        ↓
Query → Agent → Retrieval → Re-rank → LLM → Cited Answer
         ↑_____________tool_loop____________|
```

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ingest` | Add documents to the index |
| POST | `/query` | Query the RAG agent |
| GET | `/sources` | List indexed sources |
| DELETE | `/index` | Clear the vector store |

## Part of
[Cybersecurity + Automation + AI 5-Month Roadmap](https://github.com/malikatemz) — Month 4
