# AI Customer Support Triage & Auto-Escalation System

An intelligent support ticket classification pipeline that automatically categorizes incoming tickets, detects customer sentiment, and enforces deterministic escalation rules to route high-risk tickets to human agents instead of AI auto-responses.

## 🚀 Key Features
- **Structured Ticket Classification:** Uses Pydantic Enums to deterministically classify Category, Sentiment, and Priority with zero ambiguity.
- **Rule-Based Escalation Engine:** A deterministic safety layer that overrides AI judgment when cancellation, refund, or legal-risk keywords are detected — preventing AI from responding to high-risk situations.
- **Hybrid Reasoning:** Combines LLM-based contextual understanding with hard-coded business rules for production-safe decision making.

## 🛠️ Tech Stack
- Python 3.10+
- LangChain & OpenAI (Structured Output / Function Calling)
- Pydantic v2 (Enums & Schema Validation)

## 📦 Setup & Run
1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Set API key:
```bash
export OPENAI_API_KEY="your-key-here"
```
3. Run the triage pipeline:
```bash
python triage_agent.py
```
