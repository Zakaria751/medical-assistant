"""Laboratory analysis agent: flags values outside the supplied reference ranges with Pandas."""
from medical.tools import check_lab_values, run_tool


def lab_agent(state):
    calls = []
    results = run_tool("lab_agent", check_lab_values, {"labs": state["labs"]}, calls)
    notes = [] if results is not None else ["The laboratory values could not be checked."]
    return {"lab_results": results or [], "calls": calls, "notes": notes}
