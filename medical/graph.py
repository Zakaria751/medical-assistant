"""LangGraph workflow that connects the agents."""
from langgraph.graph import END, START, StateGraph

from medical.clinical_agent import clinical_agent
from medical.image_agent import image_agent
from medical.lab_agent import lab_agent
from medical.orchestrator import orchestrator, route_agents
from medical.report_agent import report_agent
from medical.research_agent import research_agent
from medical.state import CaseState
from medical.verification_agent import route_verification, verification_agent


def build_graph():
    graph = StateGraph(CaseState)
    for node in (orchestrator, image_agent, clinical_agent, lab_agent,
                 research_agent, verification_agent, report_agent):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", route_agents,
                                ["image_agent", "clinical_agent", "lab_agent", "verification_agent"])
    for name in ("image_agent", "clinical_agent", "lab_agent"):
        graph.add_edge(name, "research_agent")
    graph.add_edge("research_agent", "verification_agent")
    graph.add_conditional_edges("verification_agent", route_verification,
                                ["image_agent", "research_agent", "report_agent"])
    graph.add_edge("report_agent", END)
    return graph.compile()


def summarise_calls(calls: list[dict]) -> dict:
    """Token usage and tool-call success rate of one run."""
    tools = [call for call in calls if call["type"] == "tool"]
    return {"tokens": sum(call["tokens"] for call in calls),
            "tool_calls": len(tools),
            "tool_success": sum(call["ok"] for call in tools) / len(tools) if tools else None}
