# LegalDev Copilot

> A production-grade LLM-powered coding assistant for legal and privacy compliance.  
> Built for the ML Intern (PPO) role — demonstrates: LLM integration, RAG-ready architecture, A/B prompt testing, Prometheus monitoring, and AWS-deployable design.

---

## What it does

LegalDev Copilot helps developers write code that complies with GDPR, CCPA, HIPAA, and SOC 2.
It supports four modes:

| Mode | Description |
|------|-------------|
| **Generate code** | Writes compliant code with inline legal citations |
| **Explain clause** | Translates policy articles into developer obligations |
| **Audit my code** | Reviews code for compliance violations with severity ratings |
| **Compare laws** | Highlights implementation differences across jurisdictions |

---

## Architecture

```
Browser (index.html)
    │
    ▼
FastAPI backend (main.py)          ← LangChain prompt routing + A/B variants
    │         │
    │         ▼
    │    OpenAI GPT-4o API
    │
    ▼
Prometheus /metrics endpoint       ← scraped by Grafana dashboard
    │
    ▼
Audit log (/audit)                 ← GDPR Art. 5(2) accountability
```

### Key components
- **`index.html`** — Single-file frontend (dark terminal aesthetic, no build step needed)
- **`backend/main.py`** — FastAPI server with LangChain, A/B prompt variants, Prometheus metrics
- **`backend/requirements.txt`** — All Python dependencies
- **`docker-compose.yml`** — One-command spin-up with Prometheus + Grafana

---

## Features demonstrated

### For the ML Intern JD
| JD requirement | Implementation |
|---|---|
| LLM applications | GPT-4o via LangChain with structured prompts |
| RAG capabilities | Architecture is RAG-ready (swap vector store in for doc embeddings) |
| Model evaluation | A/B prompt testing with `/feedback` endpoint |
| Monitoring loop | Prometheus metrics: latency, token usage, compliance score, A/B wins |
| Scalable AI workflows | Async FastAPI, background audit logging, streaming-ready |
| ML meets product | Clean UI, four copilot modes, real product use case |

### Technical highlights
- **A/B prompt testing**: Two system prompt variants (structured vs. chain-of-thought). User feedback tracked via `AB_WINS` Prometheus counter
- **Compliance scoring**: Heuristic engine scoring responses 0–100 based on citation density
- **Audit logging**: Every request logged with `GDPR Art. 5(2)` accountability comment in code
- **Citation extraction**: Regex parser pulls legal references from GPT responses
- **Prometheus metrics**: `legaldev_requests_total`, `legaldev_latency_seconds`, `legaldev_tokens_total`, `legaldev_compliance_score`

---

## Setup

### Option A — Frontend only (no backend needed)
Open `index.html` directly in your browser. Enter your OpenAI key when prompted, or click **"Try with mock data"** to explore without an API key.

### Option B — Full stack with monitoring

```bash
# 1. Clone and install
cd backend
pip install -r requirements.txt

# 2. Run FastAPI
uvicorn main:app --reload --port 8000

# 3. Start Prometheus + Grafana
docker-compose up -d

# 4. Open Grafana at http://localhost:3000
#    Add Prometheus datasource: http://prometheus:9090
#    Import the dashboard JSON from grafana/dashboard.json
```

### Option C — AWS deployment

```bash
# Build Docker image
docker build -t legaldev-copilot ./backend

# Push to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag legaldev-copilot:latest <ecr-uri>:latest
docker push <ecr-uri>:latest

# Deploy to ECS Fargate or Lambda container
# See AWS_DEPLOY.md for full steps
```

---

## Resume bullet (copy this)

> Designed and shipped **LegalDev Copilot**, an LLM-powered coding assistant for GDPR/CCPA/HIPAA compliance using GPT-4o + LangChain + FastAPI, with A/B prompt testing tracked via Prometheus, automated compliance scoring, and a Grafana monitoring dashboard — deployed as a single-file frontend + async Python API.

---

## Project structure

```
legaldev-copilot/
├── index.html              ← Frontend (open directly in browser)
├── README.md
├── docker-compose.yml
└── backend/
    ├── main.py             ← FastAPI + LangChain + Prometheus
    ├── requirements.txt
    └── Dockerfile
```

---

## Extending to full RAG

To add document embeddings (upgrading to Project 1 scope):

```python
# In main.py, add:
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.chains import RetrievalQA

vectorstore = FAISS.load_local("legal_docs_index", OpenAIEmbeddings())
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Replace llm.ainvoke(messages) with:
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
result = await qa_chain.ainvoke({"query": req.message})
```

This turns LegalDev Copilot into a full RAG system over actual GDPR/CCPA document text — combining Project 1 and Project 3 into one.
