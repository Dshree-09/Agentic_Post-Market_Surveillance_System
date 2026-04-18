# 🏥 Agentic Post-Market Surveillance System

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10-green.svg)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-blue.svg)
![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg)

An enterprise-grade, **Multi-Agent RAG System** designed to revolutionize medical device Post-Market Surveillance (PMS). 

By integrating autonomous agents through **LangGraph**, harnessing high-dimensional vector search via **PostgreSQL (`pgvector`)**, and applying rigorous statistical anomaly detection, this system reduces traditional regulatory investigation times from 10+ hours to under 2 minutes.

## 🌟 Key Features

* **🤖 LangGraph Agent Coordination:** A deterministic `StateGraph` routes dynamic analysis across Complaint agents, Field Report agents, Manufacturing metrics, and external Adverse Event APIs.
* **🔎 PostgreSQL Native Vector Search:** RAG pipelines chunk, embed, and store PDFs and CSVs directly into `pgvector` columns. Retrieval is seamlessly managed natively via `<=>` cosine-distance similarity routing.
* **📈 Statistical Anomaly Detection:** Applies real-time threshold monitoring (`p < 0.05`), Isolation Forests for cluster tracking, and Poisson distributions to detect device variance automatically.
* **📝 Auto-MDR Generation:** When critical thresholds are breached, the agentic router conditionally triggers the drafting of an **FDA Form 3500A** structure, readying it for compliance review.
* **✨ Glassmorphism Streamlit UI:** A high-fidelity, aesthetically vibrant interface mapping analytics and rendering execution alerts asynchronously via FastAPI. 

## 🏗️ Architecture

```mermaid
graph TD;
    A[Streamlit UI] -->|Trigger Surveillance Run| B(FastAPI Backend)
    B --> C[LangGraph Orchestrator]
    C --> D{Agent Pipeline}
    D --> E[Complaint Agent]
    D --> F[Field Report Agent]
    D --> G[Manufacturing Agent]
    D --> H[Adverse Event Agent]
    D --> I[Anomaly Detection Agent]
    I -->|p < 0.05| J[Auto-MDR Generation Agent]
    E & F & G & H --> K[(PostgreSQL + pgvector)]
```

## 🚀 Quick Setup

This application is fully containerized using Docker, isolating its required Data Science/Machine Learning packages locally.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Dshree-09/Agentic_Post-Market_Surveillance_System.git
   cd Agentic_Post-Market_Surveillance_System
   ```

2. **Configure your environment:**
   Provide your OpenAI API key strictly for text embeddings within the `docker-compose.yml` file, or add it as an export.
   *(Note: Local alternatives like Ollama embeddings can be injected into the existing LangChain framework)*

3. **Deploy via Docker Compose:**
   ```bash
   docker-compose up --build -d
   ```

4. **Access the Application:**
   * **Dashboard Front-end:** `http://localhost:8501`
   * **FastAPI Backend:** `http://localhost:8000`

## 📁 Repository Structure

```
├── docker-compose.yml              # Multi-container orchestration (DB, API, frontend)
├── .gitignore
├── post-market-surveillance/
│   ├── Dockerfile                  # FastAPI backend dependencies
│   ├── Dockerfile.frontend         # Streamlit UI configuration
│   ├── requirements.txt            # Project dependencies (pgvector, psycopg2, langchain, etc)
│   ├── test_api.py                 # Example utility for pinging the endpoints programmatically
│   ├── frontend/
│   │   └── app.py                  # Responsive Streamlit UI
│   ├── src/
│   │   ├── agents/
│   │   │   └── orchestrator.py     # Main LangGraph StateGraph engine
│   │   ├── analytics/
│   │   │   └── anomaly_detection.py# Statistical validation checks
│   │   ├── api/
│   │   │   └── routes.py           # FastAPI endpoints
│   │   ├── core/
│   │   │   ├── config.py           # Core Pydantic settings config
│   │   │   └── database.py         # PostgreSQL initialization & handlers
│   │   └── rag/
│   │       ├── ingestion.py        # PDF/CSV vector embedding handlers
│   │       └── retriever.py        # Custom pgvector distance algorithms
```

## 📜 License
This project is licensed under the MIT License.
