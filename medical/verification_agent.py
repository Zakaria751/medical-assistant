"""Verification agent: finds conflicts, asks for a second look and decides when to abstain."""
from typing import Literal

from pydantic import BaseModel, Field

from medical.llm import ModelUnavailable, call_llm
from medical.research_agent import describe_findings

MAX_ROUNDS = 2


class Verdict(BaseModel):
    conflict: bool = Field(description="True only if the latest X-ray reading contradicts the symptoms")
    conflict_reason: str = Field(description="Empty if there is no conflict")
    relevant_pmids: list[str] = Field(description="PMIDs whose abstract is relevant to this case")
    uncertainty: Literal["low", "moderate", "high"]
    uncertainty_reason: str
    image_question: str = Field(description="What a second X-ray reading should look for")
    search_query: str = Field(description="3 to 5 keywords joined by AND for a targeted PubMed search")


PROMPT = """You verify the results of other agents in an educational pediatric chest X-ray case.
- Conflict: the X-ray is normal but the symptoms suggest pneumonia, or the X-ray shows pneumonia but the
  symptoms do not. Abnormal laboratory values alone are not a conflict.
- Relevant articles: list a PMID only if its abstract helps to interpret this case.
- Use only the results below. Never describe an input that was not supplied, and never say "diagnosis".
- Always write one neutral question for a second X-ray reading and one targeted PubMed query."""


def missing_inputs(state) -> list[str]:
    """Validation function: which of the three modalities has no usable result."""
    missing = []
    if not state.get("image_findings"):
        missing.append("No chest X-ray was analysed.")
    elif state["image_findings"][-1]["label"] == "unclear":
        missing.append("The chest X-ray could not be interpreted.")
    if not state.get("clinical", {}).get("has_symptoms"):
        missing.append("No patient symptoms were found.")
    if not any(row["flag"] != "NO RANGE" for row in state.get("lab_results", [])):
        missing.append("No laboratory values with reference ranges were found.")
    return missing


def has_conflict(state) -> bool:
    """Validation function: compare the latest X-ray label with the symptoms."""
    if not state.get("image_findings") or not state.get("clinical"):
        return False
    pair = (state["image_findings"][-1]["label"], state["clinical"]["pneumonia_suspected"])
    return pair in {("normal", "yes"), ("pneumonia", "no")}


def verification_agent(state):
    calls, notes = [], []
    round_number = state.get("verification", {}).get("round", 0) + 1
    missing, evidence = missing_inputs(state), state.get("evidence", [])
    result = {"round": round_number, "conflict": has_conflict(state), "relevant_pmids": [], "uncertainty": "high",
              "conflict_reason": "", "uncertainty_reason": "", "image_question": "", "search_query": ""}
    if state["plan"]["agents"]:
        articles = "\n".join(f"PMID {a['pmid']}: {a['title']}. {a['abstract']}" for a in evidence)
        try:
            verdict = call_llm("verification_agent", PROMPT,
                               f"{describe_findings(state)}\n\nArticles:\n{articles or 'none'}",
                               calls, schema=Verdict)
            conflict = result["conflict"] or (verdict.conflict and not missing)
            result.update(verdict.model_dump(), conflict=conflict)
            # Validation: keep only PMIDs that PubMed really returned
            known = {article["pmid"] for article in evidence}
            result["relevant_pmids"] = [pmid for pmid in verdict.relevant_pmids if pmid in known]
        except ModelUnavailable:
            notes.append("Verification model unavailable: used the validation rules only.")
    if result["conflict"] and not result["conflict_reason"]:
        result["conflict_reason"] = "The X-ray reading and the symptoms do not agree."

    # Feedback loop
    result["next"] = "report_agent"
    if round_number < MAX_ROUNDS:
        if result["conflict"]:
            result["next"] = "image_agent"  # second reading, then targeted search
            result["image_question"] = result["image_question"] or "Is there any opacity or consolidation?"
        elif not missing and not result["relevant_pmids"]:
            result["next"] = "research_agent"  # targeted search only

    # Abstention
    reasons = list(missing)
    if result["conflict"]:
        reasons.append(f"Unresolved conflict: {result['conflict_reason']}")
    if not result["relevant_pmids"]:
        reasons.append("No relevant published evidence was verified.")
    result["abstain_reasons"] = reasons
    result["abstain"] = bool(reasons)
    if result["abstain"]:
        result["uncertainty"] = "high"
        result["uncertainty_reason"] = "The problems listed above prevent a reliable assessment."
    elif round_number > 1 and result["uncertainty"] == "low":
        result["uncertainty"] = "moderate"  # the case needed a second look
    return {"verification": result, "calls": calls, "notes": notes}


def route_verification(state):
    """Conditional routing: loop back for a second look, or continue to the report."""
    return state["verification"]["next"]
