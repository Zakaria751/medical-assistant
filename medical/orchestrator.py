"""Orchestrator: reads the inputs, plans the work and routes the agents."""
from typing import Literal

from pydantic import BaseModel, Field

from medical.llm import ModelUnavailable, call_llm
from medical.tools import read_pdf_report, run_tool

AgentName = Literal["image_agent", "clinical_agent", "lab_agent"]


class Plan(BaseModel):
    agents: list[AgentName] = Field(description="Agents to run now")
    reason: str = Field(description="One sentence that explains the plan")


PROMPT = """You are the orchestrator of an educational medical assistant for chest X-ray cases.
Choose which agents to run:
- image_agent: interprets the chest X-ray
- clinical_agent: extracts symptoms and history from the text
- lab_agent: checks laboratory values against their reference ranges
Run every agent whose input is available. Skip an agent whose input is missing or unrelated to a patient."""


def orchestrator(state):
    calls, notes = [], []
    symptoms, labs = state.get("symptoms", "").strip(), list(state.get("labs") or [])
    if state.get("pdf"):
        content = run_tool("orchestrator", read_pdf_report, {"pdf": state["pdf"]}, calls)
        if content:
            symptoms = f"{symptoms}\n{content['text']}".strip()
            labs += content["labs"]
        else:
            notes.append("The PDF report could not be read.")

    inputs = {"image_agent": bool(state.get("image")), "clinical_agent": bool(symptoms), "lab_agent": bool(labs)}
    available = [name for name, present in inputs.items() if present]
    plan = {"agents": available, "reason": "Run every agent that has an input."}
    if available:
        try:
            result = call_llm("orchestrator", PROMPT,
                              f"X-ray image supplied: {bool(state.get('image'))}\n"
                              f"Text: {symptoms[:1500] or 'none'}\nLaboratory rows: {len(labs)}",
                              calls, schema=Plan)
            chosen = [name for name in available if name in result.agents]
            if chosen:
                plan = {"agents": chosen, "reason": result.reason}
        except ModelUnavailable:
            notes.append("Orchestrator model unavailable: used the rule-based plan.")
    return {"symptoms": symptoms, "labs": labs, "plan": plan, "calls": calls, "notes": notes}


def route_agents(state):
    """Conditional routing: start only the planned agents, in parallel."""
    return state["plan"]["agents"] or ["verification_agent"]
