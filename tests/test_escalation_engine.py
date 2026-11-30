import os
import unittest

# Importing triage_agent creates a ChatOpenAI client, but these tests never call it.
# Use a dummy key so the suite can run without a real API key or network access.
os.environ["OPENAI_API_KEY"] = "test-only-not-a-real-key"

from triage_agent import (
    Category,
    EscalationEngine,
    Priority,
    Sentiment,
    TicketClassification,
)


class EscalationEngineTests(unittest.TestCase):
    def make_classification(self, **overrides):
        values = {
            "category": Category.GENERAL,
            "sentiment": Sentiment.NEUTRAL,
            "priority": Priority.LOW,
            "summary": "A sample support ticket.",
            "contains_cancellation_risk": False,
        }
        values.update(overrides)
        return TicketClassification(**values)

    def test_cancellation_risk_always_escalates(self):
        result = EscalationEngine.should_escalate(
            self.make_classification(contains_cancellation_risk=True)
        )

        self.assertEqual(
            result,
            (True, "High-risk keywords detected (cancellation/refund/legal threat)."),
        )

    def test_angry_sentiment_escalates(self):
        result = EscalationEngine.should_escalate(
            self.make_classification(sentiment=Sentiment.ANGRY)
        )

        self.assertEqual(result, (True, "Customer sentiment classified as Angry."))

    def test_high_and_critical_priority_escalate(self):
        for priority in (Priority.HIGH, Priority.CRITICAL):
            with self.subTest(priority=priority):
                result = EscalationEngine.should_escalate(
                    self.make_classification(priority=priority)
                )

                self.assertEqual(result, (True, f"Ticket priority is {priority.value}."))

    def test_low_and_medium_priority_are_safe_without_other_risks(self):
        for priority in (Priority.LOW, Priority.MEDIUM):
            with self.subTest(priority=priority):
                result = EscalationEngine.should_escalate(
                    self.make_classification(priority=priority)
                )

                self.assertEqual(
                    result,
                    (False, "No escalation triggers matched. Safe for AI auto-response."),
                )


if __name__ == "__main__":
    unittest.main()
