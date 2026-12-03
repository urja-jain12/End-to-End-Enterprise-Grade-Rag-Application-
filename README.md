# Enterprise Agentic RAG — Production-Ready AI Knowledge Assistant

An enterprise-focused **Agentic Retrieval-Augmented Generation (RAG)** system designed to retrieve, reason over, and generate grounded answers from organizational knowledge sources.

Built with **LangGraph, FastAPI, Qdrant, Gemini Embeddings, FlashRank, NeMo Guardrails, and Portkey LLM Gateway**, the application goes beyond a basic RAG pipeline by incorporating intelligent retrieval, model fallback, security controls, observability, and systematic evaluation.

> **Goal:** Build a scalable, observable, and secure RAG application that can be deployed as a cloud-hosted AI service.

---

## Live Application

| Resource | Link |
|---|---|
| Live Application | [Add deployed application URL] |
| Backend API | [Add deployed API URL] |
| API Documentation | [Add deployed API URL]/docs |
| GitHub Repository | [Add repository URL] |

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [End-to-End Workflow](#end-to-end-workflow)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Core Components](#core-components)
- [RAG Evaluation](#rag-evaluation)
- [Observability](#observability)
- [Deployment Architecture](#deployment-architecture)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Future Improvements](#future-improvements)

---

## Overview

Traditional RAG applications generally follow a fixed pipeline:

`User Query → Retrieve Documents → Generate Answer`

This project implements an **Agentic RAG architecture** where the retrieval and generation workflow is orchestrated through LangGraph.

The system combines:

- Document ingestion and preprocessing.
- Semantic vector retrieval using Qdrant.
- Context refinement using FlashRank reranking.
- Agentic workflow orchestration using LangGraph.
- LLM access through Portkey Gateway.
- Model fallback and gateway-level caching.
- Input and output security using NeMo Guardrails.
- API serving through FastAPI.
- Evaluation using RAGAS.
- Observability and tracing through Pydantic Logfire and LangSmith.

The architecture separates retrieval, orchestration, generation, security, and evaluation responsibilities to make the system easier to maintain and extend.

## Key Features

### 1. Agentic RAG Pipeline
- LangGraph-based workflow orchestration.
- Structured processing of user queries.
- Context-aware retrieval and response generation.
- Modular agent nodes for independent processing stages.

### 2. Advanced Document Ingestion
Supports ingestion of multiple document formats:

- PDF
- HTML
- TXT
- DOCX
- PPTX

Documents are parsed, processed, split into chunks, converted into embeddings, and indexed for semantic retrieval.

### 3. Semantic Search with Qdrant
- Cloud-hosted vector database.
- Gemini embedding model: `gemini-embedding-2-preview`.
- 3072-dimensional embedding configuration.
- Persistent vector storage.
- Semantic similarity-based retrieval.

### 4. FlashRank Reranking
Initial vector retrieval can return semantically similar but less relevant chunks.

FlashRank reranking improves context selection by scoring retrieved passages against the original query and prioritizing more relevant results.

### 5. LLM Gateway with Portkey
Portkey acts as the centralized LLM access layer.

- Centralized model configuration.
- Primary and fallback model routing.
- Gateway-level caching.
- More manageable model integrations.
- Separation of application logic from provider-specific API calls.

### 6. Security with NeMo Guardrails
NeMo Guardrails provides conversational and security controls.

The guardrail layer is designed to handle:

- Off-topic queries.
- Jailbreak and prompt manipulation attempts.
- Restricted-domain requests.
- Greetings and conversational inputs.
- Direct handling of supported conversational interactions.

Colang rules define conversational behavior and domain restrictions.

### 7. Evaluation Framework
The project includes an evaluation pipeline for measuring RAG quality using RAGAS metrics.

The evaluation dashboard is designed to help analyze answer quality, retrieval quality, and tool behavior.

### 8. Observability
Integrated observability using:

- Pydantic Logfire
- LangSmith

These tools support tracing, debugging, and inspection of application execution and LLM workflows.

---

## System Architecture

The following diagram represents the high-level application architecture.

```mermaid
flowchart TD
    A["User"] --> B["Application UI"]
    B --> C["FastAPI Backend"]

    C --> D["NeMo Guardrails"]
    D --> E{"Input Decision"}

    E -->|"Block"| F["Guardrail Response"]
    E -->|"Handle Directly"| G["Conversational Response"]
    E -->|"Pass"| H["LangGraph Agent"]

    H --> I["Query Processing"]
    I --> J["Retrieval Layer"]

    J --> K["Gemini Embeddings"]
    K --> L[("Qdrant Vector Database")]

    L --> M["Retrieved Documents"]
    M --> N["FlashRank Reranking"]
    N --> O["Context Selection"]

    O --> P["Portkey LLM Gateway"]
    P --> Q["Primary LLM"]
    P --> R["Fallback LLM"]

    Q --> S["Generated Answer"]
    R --> S

    S --> T["Response Processing"]
    T --> U["User"]

    C -.-> V["Pydantic Logfire"]
    H -.-> W["LangSmith Tracing"]
    P -.-> V
```

### Architecture Layers

| Layer | Responsibility | Technology |
|---|---|---|
| Presentation | User interaction | Streamlit / Application UI |
| API | Request handling and endpoints | FastAPI |
| Security | Input validation and conversational controls | NeMo Guardrails |
| Orchestration | Agentic workflow | LangGraph |
| Embeddings | Text vectorization | Gemini Embeddings |
| Vector Database | Semantic document retrieval | Qdrant |
| Reranking | Context relevance optimization | FlashRank |
| LLM Gateway | Model routing, fallback, caching | Portkey |
| Observability | Tracing and debugging | Logfire, LangSmith |
| Evaluation | RAG quality assessment | RAGAS |

---

## End-to-End Workflow

### 1. Document Ingestion

```text
Documents
   ↓
Document Parsing
   ↓
Text Extraction
   ↓
Chunking and Preprocessing
   ↓
Embedding Generation
   ↓
Qdrant Vector Indexing
```

Documents are converted into searchable representations and stored in the vector database.

### 2. Query Processing

When a user submits a query:

1. FastAPI receives the request.
2. NeMo Guardrails checks the input.
3. Supported conversational inputs can be handled directly.
4. Valid knowledge-related queries are passed to the LangGraph workflow.
5. The retrieval layer generates query embeddings.
6. Qdrant retrieves semantically relevant document chunks.
7. FlashRank reranks the retrieved chunks.
8. Selected context is passed to the LLM through Portkey.
9. The model generates a context-grounded response.
10. The response is returned to the user.

### 3. Model Fallback

Portkey provides a centralized gateway for model communication.

```text
Application Request
       ↓
Portkey Gateway
       ↓
Primary Model
       ↓
Failure / Unavailability
       ↓
Configured Fallback Model
       ↓
Response
```

This helps reduce application dependency on a single model provider.

### 4. Security Workflow

```text
Incoming Query
      ↓
Input Validation
      ↓
NeMo Guardrails
      ↓
 ┌────┴───────────┐
 ↓                ↓
Restricted       Allowed
 ↓                ↓
Safe Response    RAG Workflow
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain |
| LLM Gateway | Portkey |
| LLM Providers | Groq / Configured Gateway Models |
| Embeddings | Gemini Embeddings |
| Vector Database | Qdrant Cloud |
| Reranking | FlashRank |
| Guardrails | NVIDIA NeMo Guardrails, Colang |
| Evaluation | RAGAS |
| Observability | Pydantic Logfire, LangSmith |
| Frontend / Dashboard | Streamlit |
| Document Processing | PyMuPDF and document parsers |
| Deployment | Containerized cloud deployment |

---

## Project Structure

```text
Enterprise-Agentic-RAG/
│
├── app/
│   ├── agents/
│   │   └── nodes/
│   │
│   ├── gateway/
│   │
│   ├── guardrails/
│   │   ├── rails.py
│   │   └── colang_rules.py
│   │
│   ├── ingestion/
│   │
│   ├── services/
│   │   └── retrieval/
│   │
│   └── main.py
│
├── evals/
│   ├── metrics.py
│   ├── guardrails_eval.py
│   └── app.py
│
├── ui/
│
├── DATA/
├── processed_data/
├── docs/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: Update this tree if your final repository contains additional files or different folder names.*

---

## Core Components

### LangGraph — Agentic Orchestration

LangGraph coordinates the application workflow through modular nodes.

It provides a structured approach to controlling the execution of query processing, retrieval, and response generation.

### Qdrant — Vector Search

Qdrant stores document embeddings and enables semantic similarity search.

The retrieval layer uses embeddings to identify relevant knowledge chunks for incoming queries.

### FlashRank — Reranking

FlashRank improves retrieval precision by reranking candidate passages based on their relevance to the query.

### Portkey — LLM Gateway

The gateway centralizes model access and provides configurable routing, fallback, and caching capabilities.

### NeMo Guardrails — AI Security

The guardrail layer defines the boundaries of the assistant and controls how restricted, irrelevant, and conversational inputs are handled.

### RAGAS — Evaluation

RAGAS provides metrics to evaluate different dimensions of retrieval-augmented generation quality.

---

## RAG Evaluation

A production-oriented RAG system should be evaluated beyond whether the generated answer sounds correct.

This project includes an evaluation pipeline using RAGAS.

### Evaluation Metrics

| Metric | What It Measures |
|---|---|
| Faithfulness | Whether the answer is supported by retrieved context |
| Answer Relevancy | Whether the answer addresses the user's question |
| Context Precision | Whether retrieved context is relevant |
| Context Recall | Whether relevant information is retrieved |
| Answer Correctness | Whether the generated answer matches the reference answer |
| Tool Correctness | Whether the selected tool behavior matches expected behavior |

### Evaluation Workflow

```text
Evaluation Dataset
       ↓
Question + Ground Truth
       ↓
RAG Application
       ↓
Generated Answer + Retrieved Context
       ↓
RAGAS Evaluation
       ↓
Metric Scores
       ↓
Evaluation Dashboard
```

The evaluation interface helps inspect metric scores and identify weaknesses in the retrieval and generation pipeline.

**Important:** Evaluation scores should be generated from actual evaluation runs. No benchmark values are claimed in this README.

---

## Observability

Observability is essential for understanding the behavior of an AI application.

### Pydantic Logfire
Used for application-level observability and execution tracing.

### LangSmith
Used for inspecting LangChain/LangGraph execution and debugging agent workflows.

The combined observability layer helps investigate:

- Request execution.
- Agent workflow behavior.
- Retrieval and generation stages.
- LLM interactions.
- Application errors and latency.

---

## Deployment Architecture

The application is designed to run as a cloud-hosted service.

```mermaid
flowchart TD
    A["User / Browser"] --> B["Deployed UI"]
    B --> C["Cloud API Endpoint"]
    C --> D["FastAPI Application"]
    D --> E["Guardrails + LangGraph"]
    E --> F["Portkey Gateway"]
    E --> G["Qdrant Cloud"]
    F --> H["LLM Provider"]
    D -.-> I["Logfire / LangSmith"]
```

### Deployment Considerations

- Backend and UI are deployed as application services.
- Environment secrets are configured through deployment environment variables.
- Qdrant is accessed as a managed cloud vector database.
- LLM requests are routed through Portkey.
- The backend exposes API endpoints for application integration.
- Logs and traces can be inspected through the observability platforms.

**Deployment links and provider-specific configuration should be added once the final deployment details are confirmed.**

---

## Getting Started

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_DIRECTORY>
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows — Git Bash**

```bash
source .venv/Scripts/activate
```

**Windows — PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
# LLM Provider
GROQ_API_KEY=

# Portkey Gateway
PORTKEY_API_KEY=

# Gemini Embeddings
GOOGLE_API_KEY=

# Qdrant
QDRANT_URL=
QDRANT_API_KEY=

# Observability
LOGFIRE_TOKEN=
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true

# Evaluation
JUDGE_GROQ=
```

Use the variable names expected by your actual application configuration. Never commit real API keys or secrets.

### 5. Start the Backend

```bash
uvicorn app.main:app --reload
```

Backend:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

### 6. Start the Evaluation Dashboard

Open a separate terminal:

```bash
streamlit run evals/app.py
```

The evaluation dashboard can be used to execute and inspect the configured RAG evaluation pipeline.

---

## API Reference

### Query Endpoint

**POST** `/query`

Processes a user query through the application workflow.

Example request:

```json
{
  "q": "Explain the architecture of Kubernetes."
}
```

*The exact request schema may differ depending on the implemented Pydantic request model.*

### Guardrails Endpoint

**POST** `/guardrails/check`

Checks whether an input should be blocked or passed through the configured guardrail layer.

Example request:

```json
{
  "q": "Tell me a joke."
}
```

Example decision structure:

```json
{
  "question": "Tell me a joke.",
  "blocked": true,
  "decision": "BLOCK",
  "message": "Request handled by configured guardrails.",
  "status": "success"
}
```

The response above illustrates the decision structure; actual responses depend on the configured Colang rules and runtime behavior.

---

## Engineering Considerations

This project explores several important production AI engineering concepts:

- Separation of concerns across application layers.
- Modular agentic workflow orchestration.
- Externalized LLM provider configuration.
- Model fallback through a gateway.
- Semantic retrieval and reranking.
- Input security and domain restrictions.
- Evaluation-driven quality monitoring.
- Centralized tracing and observability.
- Cloud-hosted application architecture.

---

## Future Improvements

- Persistent LangGraph state using PostgreSQL.
- Semantic response caching using Redis.
- Hybrid retrieval combining keyword and vector search.
- Multi-tenant retrieval with strict tenant isolation.
- CI/CD-based automated evaluation.
- Improved evaluation checkpointing and resumability.
- Advanced multimodal document parsing.
- Retrieval latency and throughput benchmarking.
- Authentication, authorization, and rate limiting.
- Automated guardrail regression testing.

---

## Learning Outcomes

Through this project, I explored the engineering challenges involved in moving beyond a basic RAG chatbot toward a production-oriented AI application.

Key areas include:

1. Designing agentic RAG workflows using LangGraph.
2. Building document ingestion and vector retrieval pipelines.
3. Improving retrieval relevance using reranking.
4. Integrating multiple LLMs through a gateway.
5. Implementing AI security controls with NeMo Guardrails.
6. Evaluating RAG systems using RAGAS.
7. Monitoring AI workflows through tracing and observability.
8. Structuring an application for cloud deployment.

---

## Author

**Urja Jain**



---

⭐ If you find this project useful, consider giving the repository a star.

**Built to explore the engineering behind scalable, secure, and observable Agentic RAG systems.**
