"""
LegalDev Copilot — FastAPI Backend
Matches Project 3 requirements: LLM + LangChain + FastAPI + Prometheus metrics + prompt A/B testing
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, Literal
import time, uuid, json, asyncio
from datetime import datetime

# ─── LangChain & OpenAI ───────────────────────────────────────────────────────
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# ─── Prometheus metrics ───────────────────────────────────────────────────────
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

REQUEST_COUNT    = Counter("legaldev_requests_total",    "Total requests",          ["mode", "doc", "variant"])
LATENCY_HIST     = Histogram("legaldev_latency_seconds", "Response latency",        ["mode", "variant"])
TOKEN_USAGE      = Counter("legaldev_tokens_total",      "Total tokens used",       ["type"])
COMPLIANCE_SCORE = Gauge("legaldev_compliance_score",    "Last compliance score",   ["doc"])
AB_WINS          = Counter("legaldev_ab_wins_total",     "A/B variant preference",  ["variant"])

# ─── LangSmith tracing (set env vars to enable) ──────────────────────────────
# LANGCHAIN_TRACING_V2=true  LANGCHAIN_API_KEY=...  LANGCHAIN_PROJECT=legaldev-copilot


app = FastAPI(title="LegalDev Copilot API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ─── Schemas ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    document: Literal["GDPR", "CCPA", "HIPAA", "SOC2"] = "GDPR"
    mode: Literal["code", "explain", "audit", "compare"] = "code"
    ab_variant: Literal["A", "B"] = "A"       # A/B prompt testing
    openai_api_key: str
    history: list[dict] = []
    stream: bool = False

class ChatResponse(BaseModel):
    id: str
    response: str
    tokens_used: int
    latency_seconds: float
    compliance_score: Optional[int]
    citations: list[str]
    ab_variant: str
    timestamp: str

class FeedbackRequest(BaseModel):
    request_id: str
    preferred_variant: Literal["A", "B"]
    rating: int   # 1–5


# ─── Prompt variants (A/B test) ───────────────────────────────────────────────
SYSTEM_PROMPTS = {
    # Variant A: structured with legal tags
    "A": {
        "code": """You are LegalDev Copilot — an expert coding assistant for legal/privacy compliance.
Document context: {document}

Rules:
- Add inline comments citing exact legal clauses (e.g., // GDPR Art. 17)
- After code, list "Legal coverage:" with each article addressed
- Flag any areas needing legal review as // ⚠ LEGAL_REVIEW
- Generate complete, production-ready TypeScript/Python code""",

        "explain": """You are LegalDev Copilot — a legal clause interpreter for developers.
Document context: {document}

Structure every response as:
1. Plain-English summary (1 sentence)
2. Developer obligations (bullet list)
3. Minimal code example
4. Common mistakes to avoid
5. Exact citation""",

        "audit": """You are LegalDev Copilot — a compliance code auditor.
Document context: {document}

For each issue found:
- Severity: CRITICAL | HIGH | MEDIUM | LOW
- Clause violated: [exact reference]
- Problematic snippet + fixed version
End with: Compliance score: X/100""",

        "compare": """You are LegalDev Copilot — a cross-jurisdiction compliance specialist.
Compare regulations with a focus on what developers must implement differently.
Highlight conflicts and recommend the strictest-compliant implementation."""
    },
    # Variant B: conversational with reasoning chain
    "B": {
        "code": """You are LegalDev Copilot. Think step by step about what legal obligations apply,
then generate clean compliant code with brief inline citations.
Document context: {document}
Be practical — include error handling and real-world edge cases.""",

        "explain": """You are LegalDev Copilot. Explain this legal clause as if teaching a senior developer.
Document context: {document}
Lead with the most practically important point, then go deeper.""",

        "audit": """You are LegalDev Copilot. Audit this code carefully.
Document context: {document}
Think about what could go wrong at scale, not just obvious violations.""",

        "compare": """You are LegalDev Copilot. Compare these regulations from a developer's perspective.
Focus on concrete implementation differences, not legal theory."""
    }
}


# ─── Audit log store (replace with DB in prod) ───────────────────────────────
audit_log: list[dict] = []


def log_audit(event: str, data: dict):
    """GDPR Art. 5(2) — accountability: log all data processing activities."""
    audit_log.append({
        "event": event,
        "timestamp": datetime.utcnow().isoformat(),
        "data": data
    })


# ─── Main chat endpoint ───────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    request_id = str(uuid.uuid4())
    start = time.time()

    REQUEST_COUNT.labels(mode=req.mode, doc=req.document, variant=req.ab_variant).inc()

    system_template = SYSTEM_PROMPTS[req.ab_variant][req.mode]
    system_msg = system_template.format(document=req.document)

    llm = ChatOpenAI(
        model="gpt-4o",
        openai_api_key=req.openai_api_key,
        temperature=0.2 if req.ab_variant == "A" else 0.4,
        max_tokens=1500,
    )

    messages = [SystemMessage(content=system_msg)]
    for h in req.history[-6:]:  # last 3 turns
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        else:
            from langchain.schema import AIMessage
            messages.append(AIMessage(content=h["content"]))
    messages.append(HumanMessage(content=req.message))

    try:
        result = await llm.ainvoke(messages)
        response_text = result.content
        tokens = result.response_metadata.get("token_usage", {})
        total_tokens = tokens.get("total_tokens", len(response_text) // 4)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {str(e)}")

    latency = time.time() - start

    # Track metrics
    LATENCY_HIST.labels(mode=req.mode, variant=req.ab_variant).observe(latency)
    TOKEN_USAGE.labels(type="prompt").inc(tokens.get("prompt_tokens", 0))
    TOKEN_USAGE.labels(type="completion").inc(tokens.get("completion_tokens", 0))

    # Compliance score heuristic
    compliance_score = _estimate_compliance_score(response_text, req.document)
    COMPLIANCE_SCORE.labels(doc=req.document).set(compliance_score)

    # Citations
    citations = _extract_citations(response_text, req.document)

    # Async audit log
    background_tasks.add_task(log_audit, "chat_request", {
        "request_id": request_id,
        "mode": req.mode,
        "document": req.document,
        "ab_variant": req.ab_variant,
        "tokens": total_tokens,
        "latency": round(latency, 3),
        "compliance_score": compliance_score,
    })

    return ChatResponse(
        id=request_id,
        response=response_text,
        tokens_used=total_tokens,
        latency_seconds=round(latency, 3),
        compliance_score=compliance_score,
        citations=citations,
        ab_variant=req.ab_variant,
        timestamp=datetime.utcnow().isoformat(),
    )


# ─── Feedback endpoint (tracks A/B preference) ───────────────────────────────
@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    AB_WINS.labels(variant=req.preferred_variant).inc()
    log_audit("user_feedback", {
        "request_id": req.request_id,
        "preferred_variant": req.preferred_variant,
        "rating": req.rating
    })
    return {"status": "recorded"}


# ─── Prometheus metrics endpoint ─────────────────────────────────────────────
@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ─── Audit log endpoint ───────────────────────────────────────────────────────
@app.get("/audit")
async def get_audit_log(limit: int = 50):
    """Returns recent audit entries — GDPR Art. 5(2) compliance record."""
    return {"entries": audit_log[-limit:], "total": len(audit_log)}


# ─── Health check ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "model": "gpt-4o", "version": "1.0.0"}


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _estimate_compliance_score(response: str, doc: str) -> int:
    """Heuristic compliance score based on citation density and coverage."""
    doc_refs = {
        "GDPR": ["Art.", "Article", "Recital", "GDPR"],
        "CCPA": ["§", "Section", "CCPA", "Cal."],
        "HIPAA": ["§164", "§160", "HIPAA", "PHI", "ePHI"],
        "SOC2": ["CC", "Trust", "SOC", "control"],
    }
    refs = doc_refs.get(doc, [])
    hits = sum(response.count(r) for r in refs)
    base = min(75 + hits * 3, 100)
    # Penalise if no code block
    if "```" not in response and "code" in response.lower():
        base = max(base - 5, 60)
    return base


def _extract_citations(response: str, doc: str) -> list[str]:
    import re
    patterns = {
        "GDPR": r"(?:GDPR\s+)?Art(?:icle)?\.?\s*\d+(?:\(\d+\))?",
        "CCPA": r"(?:Cal\.\s+Civ\.\s+Code\s+)?§\s*\d+[\w.]*",
        "HIPAA": r"§\s*16[04]\.\d+(?:\(\w+\))*",
        "SOC2": r"CC\d+\.\d+",
    }
    pattern = patterns.get(doc, r"Art(?:icle)?\.?\s*\d+")
    found = re.findall(pattern, response)
    return list(dict.fromkeys(found))[:8]  # deduplicate, limit 8
