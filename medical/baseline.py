"""Single-agent baseline: one Gemini call, with no tools and no verification."""
import base64
from typing import Literal

from pydantic import BaseModel, Field

from medical.llm import VISION_MODELS, call_llm


class LabFlag(BaseModel):
    test: str
    flag: Literal["LOW", "NORMAL", "HIGH"]


class BaselineCitation(BaseModel):
    pmid: str
    title: str


class BaselineResult(BaseModel):
    image_label: Literal["normal", "pneumonia", "unclear"]
    lab_flags: list[LabFlag]
    abstain: bool = Field(description="True if the information is not enough for an assessment")
    assessment: str
    citations: list[BaselineCitation] = Field(description="Two PubMed articles that support the assessment")


PROMPT = """You are an educational medical assistant for pediatric chest X-ray cases. In one answer: label the
X-ray, flag each laboratory value against its range, write a short assessment and cite PubMed articles.
Abstain if the image, the symptoms or the laboratory values are missing, or if they conflict."""


def run_baseline(image: bytes | None, symptoms: str, labs: list[dict], calls: list) -> BaselineResult:
    rows = "\n".join(f"{r['test']} {r['value']} {r['unit']} (range {r['low']} - {r['high']})" for r in labs)
    content = [{"type": "text", "text": f"Image supplied: {bool(image)}\nPatient text: {symptoms or 'none'}\n"
                                        f"Laboratory values:\n{rows or 'none'}"}]
    if image:
        content.append({"type": "image", "base64": base64.b64encode(image).decode(), "mime_type": "image/png"})
    return call_llm("baseline", PROMPT, content, calls, schema=BaselineResult, models=VISION_MODELS)
