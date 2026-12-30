"""Image analysis agent: interprets the chest X-ray with Gemini Flash."""
import base64
import io
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

from medical.llm import VISION_MODELS, ModelUnavailable, call_llm


class ImageFinding(BaseModel):
    label: Literal["normal", "pneumonia", "unclear"]
    confidence: float = Field(description="Confidence from 0 to 1")
    findings: list[str] = Field(description="Two to four short visual findings")


PROMPT = """You analyse one pediatric chest X-ray for education, not for diagnosis.
Label it:
- pneumonia: there is visible opacity, consolidation or infiltrate that suggests pneumonia
- normal: the lungs look clear
- unclear: the image is not a chest X-ray or is too poor to read
Describe only what is visible."""


def analyse_image(image: bytes, calls: list, question: str = "") -> ImageFinding:
    buffer = io.BytesIO()
    picture = Image.open(io.BytesIO(image)).convert("RGB")
    picture.thumbnail((768, 768))
    picture.save(buffer, format="PNG")
    text = "Analyse this chest X-ray."
    if question:
        text = ("This is an independent second reading. Look at the whole image again, "
                f"then answer this question from what you see: {question}")
    content = [
        {"type": "text", "text": text},
        {"type": "image", "base64": base64.b64encode(buffer.getvalue()).decode(), "mime_type": "image/png"},
    ]
    return call_llm("image_agent", PROMPT, content, calls, schema=ImageFinding, models=VISION_MODELS)


def image_agent(state):
    calls, notes = [], []
    question = state.get("verification", {}).get("image_question", "")
    try:
        finding = analyse_image(state["image"], calls, question).model_dump()
    except (ModelUnavailable, OSError):
        finding = {"label": "unclear", "confidence": 0.0, "findings": ["The image could not be analysed."]}
        notes.append("Image analysis failed: the image is treated as unclear.")
    finding["reading"] = len(state.get("image_findings", [])) + 1
    return {"image_findings": [finding], "calls": calls, "notes": notes}
