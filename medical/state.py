"""Shared state that every agent reads from and writes to."""
import operator
from typing import Annotated, TypedDict


def merge_evidence(old: list, new: list) -> list:
    """Add new articles to the evidence list without repeating a PMID."""
    known = {article["pmid"] for article in old}
    return old + [article for article in new if article["pmid"] not in known]


class CaseState(TypedDict, total=False):
    # Inputs
    image: bytes
    symptoms: str
    labs: list[dict]
    pdf: bytes
    # Agent outputs. Annotated fields are appended to, not overwritten.
    plan: dict
    image_findings: Annotated[list[dict], operator.add]
    clinical: dict
    lab_results: list[dict]
    evidence: Annotated[list[dict], merge_evidence]
    verification: dict
    report: dict
    # Tracking
    calls: Annotated[list[dict], operator.add]
    notes: Annotated[list[str], operator.add]
