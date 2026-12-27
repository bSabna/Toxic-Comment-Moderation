# Comment Moderation: Hybrid ML + LLM Pipeline

A comment moderation system that uses a fast, cheap classifier first and calls an LLM only when the classifier is unsure. Built with privacy, governance, guardrails, structural integrity and a full evaluation harness.

> Status: Phase 1 (setup) complete. See the build plan below.

## Pipeline

mask PII -> classify (logistic regression) -> route by confidence -> LLM review (only if uncertain) -> decide -> audit log

## Build phases

1. Setup
2. Data (Jigsaw for training, hand-labeled YouTube sample for real-world testing)
3. Privacy layer (PII masking)
4. Fast classifier
5. LLM reviewer with retry limit and circuit breaker
6. Routing pipeline, guardrails, human review queue, audit log
7. FastAPI service
8. Evaluation harness
9. Streamlit dashboard
10. Governance doc, README polish, deployment

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your keys
pytest
```

## Privacy note

Raw comments are never committed to Git. Only code, metrics and masked examples belong in this repository.
