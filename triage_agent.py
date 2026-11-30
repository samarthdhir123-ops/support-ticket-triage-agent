import os
from enum import Enum
from typing import List, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

# ---------------------------------------------------------
# 1. Strict Classification Schema (Enums for determinism)
# ---------------------------------------------------------
class Category(str, Enum):
    BILLING = "Billing"
    TECHNICAL = "Technical"
    SALES = "Sales"
    GENERAL = "General"

class Sentiment(str, Enum):
    ANGRY = "Angry"
    FRUSTRATED = "Frustrated"
    NEUTRAL = "Neutral"
    HAPPY = "Happy"

class Priority(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"

class TicketClassification(BaseModel):
    category: Category = Field(description="The primary category of the support ticket.")
    sentiment: Sentiment = Field(description="The emotional tone detected in the customer's message.")
    priority: Priority = Field(description="Urgency level required to resolve the issue.")
    summary: str = Field(description="A one-sentence summary of the customer's issue.")
    contains_cancellation_risk: bool = Field(description="True if the customer mentions cancelling, refund demands, or legal threats.")
    suggested_ai_response: Optional[str] = Field(
        None, description="A safe, empathetic draft response IF the ticket does not require human escalation."
    )

# ---------------------------------------------------------
# 2. LLM Classification Chain
# ---------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
structured_classifier = llm.with_structured_output(TicketClassification)

TRIAGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a Customer Support Triage AI. Analyze the incoming ticket and classify it precisely. "
     "Be strict about detecting anger, frustration, or cancellation/refund/legal risk. "
     "Only draft an AI response if the issue is low-risk and does not require human intervention."),
    ("user", "Customer Ticket:\n{ticket_text}")
])

# ---------------------------------------------------------
# 3. Rule-Based Escalation Engine (Deterministic Safety Layer)
# ---------------------------------------------------------
class EscalationEngine:
    @staticmethod
    def should_escalate(classification: TicketClassification) -> tuple[bool, str]:
        # Rule 1: Hard override - cancellation/refund/legal risk always escalates
        if classification.contains_cancellation_risk:
            return True, "High-risk keywords detected (cancellation/refund/legal threat)."

        # Rule 2: Sentiment-based escalation
        if classification.sentiment == Sentiment.ANGRY:
            return True, "Customer sentiment classified as Angry."

        # Rule 3: Priority-based escalation
        if classification.priority in [Priority.CRITICAL, Priority.HIGH]:
            return True, f"Ticket priority is {classification.priority.value}."

        return False, "No escalation triggers matched. Safe for AI auto-response."

# ---------------------------------------------------------
# 4. Full Pipeline Orchestration
# ---------------------------------------------------------
class SupportTriagePipeline:
    def __init__(self):
        self.chain = TRIAGE_PROMPT | structured_classifier
        self.escalation_engine = EscalationEngine()

    def process_ticket(self, ticket_text: str) -> dict:
        classification = self.chain.invoke({"ticket_text": ticket_text})
        escalate, reason = self.escalation_engine.should_escalate(classification)

        return {
            "ticket_text": ticket_text,
            "classification": classification,
            "escalate_to_human": escalate,
            "escalation_reason": reason
        }

# ---------------------------------------------------------
# 5. Simulation Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    console.print(Panel("[bold green]AI Customer Support Triage & Auto-Escalation System[/bold green]", expand=False))

    pipeline = SupportTriagePipeline()

    sample_tickets = [
        "Hi, I just wanted to know what time your support team is available tomorrow. Thanks!",
        
        "This is the THIRD time my payment has failed and I've been charged twice! This is unacceptable, I want a refund immediately or I'm cancelling my subscription and reporting this to my bank.",
        
        "My dashboard is loading really slowly today, can someone check if there's an outage?",
        
        "I am extremely frustrated. Your app crashed and I lost 3 hours of work. If this happens again I will be taking legal action against your company."
    ]

    table = Table(title="Ticket Triage Results")
    table.add_column("Ticket Preview", style="cyan", no_wrap=False, width=35)
    table.add_column("Category", style="blue")
    table.add_column("Sentiment", style="yellow")
    table.add_column("Priority", style="magenta")
    table.add_column("Escalate?", style="red")
    table.add_column("Reason", style="white", width=30)

    for ticket in sample_tickets:
        result = pipeline.process_ticket(ticket)
        cls = result["classification"]
        
        escalate_display = "🚨 YES" if result["escalate_to_human"] else "✅ NO (AI Handled)"
        
        table.add_row(
            ticket[:35] + "...",
            cls.category.value,
            cls.sentiment.value,
            cls.priority.value,
            escalate_display,
            result["escalation_reason"]
        )

    console.print(table)

    # Detailed view for escalated tickets
    console.print("\n[bold underline]Detailed Breakdown:[/bold underline]\n")
    for ticket in sample_tickets:
        result = pipeline.process_ticket(ticket)
        cls = result["classification"]
        console.print(Panel(
            f"[bold]Summary:[/bold] {cls.summary}\n"
            f"[bold]Cancellation Risk:[/bold] {cls.contains_cancellation_risk}\n"
            f"[bold]Escalated:[/bold] {result['escalate_to_human']} ({result['escalation_reason']})\n"
            f"[bold]AI Draft Response:[/bold] {cls.suggested_ai_response or 'N/A - Routed to Human Agent'}",
            title=f"[cyan]{ticket[:50]}...[/cyan]"
        ))
