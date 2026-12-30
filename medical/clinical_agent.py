"""Clinical analysis agent: extracts symptoms and history, with knowledge retrieval."""
import re
from typing import Literal

from pydantic import BaseModel, Field

from medical.llm import ModelUnavailable, call_llm
from medical.tools import run_tool, search_knowledge


class ClinicalFinding(BaseModel):
    has_symptoms: bool = Field(description="False if the text does not describe how the patient feels")
    symptoms: list[str]
    history: list[str] = Field(description="Age, duration, past conditions, exposures")
    pneumonia_suspected: Literal["yes", "no", "unclear"] = Field(
        description="Do the symptoms alone suggest pneumonia?")
    explanation: str = Field(description="One or two sentences")


SEARCH_PROMPT = "Call search_knowledge once with the main symptoms from the patient text as keywords."
EXTRACT_PROMPT = """You extract clinical information from synthetic patient text for education.
Use only what the text says. Do not invent symptoms. Use the notes to judge if the symptoms suggest pneumonia:
- yes: for example fever with cough and fast or difficult breathing
- no: mild upper respiratory symptoms, or no respiratory symptoms
- unclear: between the two"""
KEYWORDS = ["fever", "cough", "wheezing", "chest pain", "vomiting", "runny nose", "sore throat",
            "fast breathing", "shortness of breath"]


def clinical_agent(state):
    calls, notes, text = [], [], state["symptoms"][:3000]
    try:
        request = call_llm("clinical_agent", SEARCH_PROMPT, text, calls, tools=[search_knowledge])
        args = request[0]["args"]
    except ModelUnavailable:
        args = {"query": text}
    sources = run_tool("clinical_agent", search_knowledge, args, calls) or []

    try:
        reference = "\n".join(f"- {note['title']}: {note['text']}" for note in sources)
        clinical = call_llm("clinical_agent", EXTRACT_PROMPT, f"Notes:\n{reference}\n\nPatient text:\n{text}",
                            calls, schema=ClinicalFinding).model_dump()
    except ModelUnavailable:
        found = [word for word in KEYWORDS
                 if re.search(word, text.lower()) and not re.search(rf"no {word}", text.lower())]
        clinical = {"has_symptoms": bool(found), "symptoms": found, "history": [],
                    "pneumonia_suspected": "unclear", "explanation": "Keyword search only."}
        notes.append("Clinical model unavailable: used the keyword search.")
    clinical["sources"] = [{"title": note["title"], "url": note["url"]} for note in sources]
    return {"clinical": clinical, "calls": calls, "notes": notes}
