from langgraph.graph import END, StateGraph

from agent.nodes import (
    check_relevance,
    execute_and_validate,
    format_response,
    generate_sql,
    handle_irrelevant,
    retrieve_schema_node,
)
from agent.state import AgentState


def route_relevance(state: AgentState):
    if state.get("force_relevant", False):
        return "retrieve_schema"
    return "retrieve_schema" if state["is_relevant"] else "handle_irrelevant"


def route_execution(state: AgentState):
    if state.get("error") and state["attempts"] < 3:
        return "generate_sql"
    if state.get("error"):
        return END
    return "format_response"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("check_relevance", check_relevance)
    g.add_node("handle_irrelevant", handle_irrelevant)
    g.add_node("retrieve_schema", retrieve_schema_node)
    g.add_node("generate_sql", generate_sql)
    g.add_node("execute_and_validate", execute_and_validate)
    g.add_node("format_response", format_response)

    g.set_entry_point("check_relevance")
    g.add_conditional_edges("check_relevance", route_relevance)
    g.add_edge("handle_irrelevant", END)
    g.add_edge("retrieve_schema", "generate_sql")
    g.add_edge("generate_sql", "execute_and_validate")
    g.add_conditional_edges("execute_and_validate", route_execution)
    g.add_edge("format_response", END)

    return g.compile()
