"""Research agent: retrieves published evidence from PubMed."""
from medical.llm import ModelUnavailable, call_llm
from medical.tools import run_tool, search_pubmed

DEFAULT_QUERY = "pneumonia AND children AND chest radiography"
PROMPT = """You find published evidence for an educational pediatric chest X-ray case.
Call search_pubmed once. Use 3 to 5 plain medical keywords joined by AND.
Do not use quotes, dates or patient details."""


def describe_findings(state) -> str:
    """Short text summary of the agent results, shared with the verifier and the report agent."""
    lines = [f"X-ray reading {item['reading']}: {item['label']} (confidence {item['confidence']:.2f}): "
             + "; ".join(item["findings"]) for item in state.get("image_findings", [])]
    if not lines:
        lines.append("X-ray: not supplied.")
    clinical = state.get("clinical")
    if clinical:
        lines.append(f"Symptoms: {', '.join(clinical['symptoms']) or 'none'}. "
                     f"History: {', '.join(clinical['history']) or 'none'}. "
                     f"Symptoms suggest pneumonia: {clinical['pneumonia_suspected']}.")
    else:
        lines.append("Symptoms: not supplied.")
    if state.get("lab_results"):
        lines.append("Laboratory flags: " + ", ".join(
            f"{row['test']} {row['value']} {row['unit']} ({row['flag']})" for row in state["lab_results"]))
    else:
        lines.append("Laboratory values: not supplied.")
    return "\n".join(lines)


def research_agent(state):
    calls, notes = [], []
    query = state.get("verification", {}).get("search_query")  # targeted search asked for by the verifier
    if not query:
        try:
            request = call_llm("research_agent", PROMPT, describe_findings(state), calls, tools=[search_pubmed])
            query = request[0]["args"].get("query", DEFAULT_QUERY)
        except ModelUnavailable:
            query = DEFAULT_QUERY
            notes.append("Research model unavailable: used the default PubMed query.")
    articles = run_tool("research_agent", search_pubmed, {"query": query}, calls)
    if articles == [] and query != DEFAULT_QUERY:  # the query was too narrow
        articles = run_tool("research_agent", search_pubmed, {"query": DEFAULT_QUERY}, calls)
    if articles is None:
        notes.append("PubMed could not be reached.")
    return {"evidence": articles or [], "calls": calls, "notes": notes}
