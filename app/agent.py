from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.tools import tool


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def calculate_skill_gap(resume_skills: list[str], required_skills: list[str]) -> dict:
    """Compare resume skills with required job skills."""

    resume = {s.lower() for s in resume_skills}

    matched = [s for s in required_skills if s.lower() in resume]

    missing = [s for s in required_skills if s.lower() not in resume]

    return {"matched_skills": matched, "missing_skills": missing}


tools = [calculate_skill_gap]

llm = ChatOllama(model="llama3.2", temperature=0)

llm_with_tools = llm.bind_tools(tools)


def chatbot(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")

builder.add_conditional_edges("chatbot", tools_condition)

builder.add_edge("tools", "chatbot")

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)
