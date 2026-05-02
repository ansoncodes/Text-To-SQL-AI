from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    question: str
    messages: Annotated[list[BaseMessage], add_messages]
    schema_context: str
    sql_query: str
    query_result: str
    final_answer: str
    attempts: int
    is_relevant: bool
    force_relevant: bool
    error: str
