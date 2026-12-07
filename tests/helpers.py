import json
import re
from pathlib import Path

from app.agents.graph import DIAGNOSIS_PROMPT, PLANNER_PROMPT, SUPERVISOR_PROMPT
from app.llm import ModelTurn, ToolCall

MANUAL = Path(__file__).resolve().parent.parent / "data" / "manuals" / "electric_motor_manual.pdf"


class FakeModel:
    """Scripted stand-in for call_model: routes to documents once, searches, then answers."""

    def __init__(self, severity="low", action="Check the bearing grease.", invent=True):
        self.severity, self.action, self.invent = severity, action, invent
        self.calls = []

    async def __call__(self, messages, system, tools=None):
        self.calls.append(system[:40])
        prompt = messages[0]["content"]
        if system == SUPERVISOR_PROMPT:
            done = "documents" in prompt.split("Already ran:")[-1]
            return ModelTurn(json.dumps({"next": "synthesize" if done else "documents"}))
        if system == DIAGNOSIS_PROMPT:
            valid = json.loads(re.search(r"Valid citations: (\[.*\])", prompt).group(1))
            cites = valid[:1] + (["[made-up manual, p.99]"] if self.invent else [])
            return ModelTurn(
                json.dumps(
                    {
                        "summary": "Bearing wear is the likely cause.",
                        "possible_causes": [
                            {"cause": "Bearing wear", "rank": 1, "supporting_citations": cites}
                        ],
                        "sensor_findings": [
                            {"metric": "temperature", "finding": "temperature is 999 C"}
                        ],
                        "recommended_action": self.action,
                        "severity": self.severity,
                    }
                )
            )
        if system == PLANNER_PROMPT:
            return ModelTurn(
                json.dumps(
                    {
                        "recommended_action": self.action,
                        "urgency": "soon",
                        "recommended_checks": ["Lock out the motor first."],
                    }
                )
            )
        if len(messages) == 1:  # a specialist's first step: search
            return ModelTurn(
                tool_calls=[
                    ToolCall(
                        "t1", "search_technical_documents", {"query": "excessive vibration bearing"}
                    )
                ]
            )
        return ModelTurn("Found the vibration section.")
