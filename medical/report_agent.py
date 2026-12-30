"""Report agent: consolidates the verified results, or abstains."""
from pydantic import BaseModel, Field

from medical.llm import ModelUnavailable, call_llm
from medical.research_agent import describe_findings

DISCLAIMER = ("Educational prototype that uses public and synthetic data. "
              "This is not a clinical diagnosis and must not guide treatment.")


class Citation(BaseModel):
    pmid: str
    statement: str = Field(description="One sentence: what this abstract says that is relevant to the case")


class ReportText(BaseModel):
    assessment: str = Field(description="One paragraph of 3 to 5 sentences")
    citations: list[Citation]


PROMPT = """You write a preliminary educational assessment from verified results.
Explain how the X-ray, the symptoms and the laboratory flags fit together, and state the uncertainty.
Use words such as "suggests" and "is consistent with". Never state a diagnosis and never advise treatment.
Mention only findings and symptoms that are listed below, in the same words. Do not add details.
Cite only the supplied articles, and only for what their abstracts say."""


def report_agent(state):
    calls, notes, check = [], [], state["verification"]
    articles = [a for a in state.get("evidence", []) if a["pmid"] in check["relevant_pmids"]]
    report = {"abstained": check["abstain"], "reasons": check["abstain_reasons"], "disclaimer": DISCLAIMER,
              "uncertainty": check["uncertainty"], "uncertainty_reason": check["uncertainty_reason"]}
    if check["abstain"]:
        report["assessment"] = "The system abstains: the available information is not enough for an assessment."
        statements = {}
    else:
        try:
            text = "\n".join(f"PMID {a['pmid']}: {a['title']}. {a['abstract']}" for a in articles)
            result = call_llm("report_agent", PROMPT,
                              f"{describe_findings(state)}\nUncertainty: {check['uncertainty']} "
                              f"({check['uncertainty_reason']})\n\nArticles:\n{text}", calls, schema=ReportText)
            report["assessment"] = result.assessment
            statements = {item.pmid.strip(): item.statement for item in result.citations}
        except ModelUnavailable:
            report["assessment"] = describe_findings(state)
            statements = {a["pmid"]: "" for a in articles}
            notes.append("Report model unavailable: the verified findings are listed without a summary.")
    # Citation check: an article is shown only if PubMed returned it and the verifier accepted it
    report["evidence"] = [{"pmid": a["pmid"], "title": a["title"], "year": a["year"], "url": a["url"],
                           "statement": statements.get(a["pmid"], "")}
                          for a in articles if check["abstain"] or a["pmid"] in statements]
    return {"report": report, "calls": calls, "notes": notes}
