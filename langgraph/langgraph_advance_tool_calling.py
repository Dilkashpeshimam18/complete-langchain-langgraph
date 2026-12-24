from typing import TypedDict, Annotated

from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver


# 1. Define graph state
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# 2. Define tools
@tool
def calculate_skill_gap(resume_skills: list[str], required_skills: list[str]) -> dict:
    """Compare resume skills with job-required skills."""

    resume_set = {s.lower() for s in resume_skills}

    matched = [skill for skill in required_skills if skill.lower() in resume_set]

    missing = [skill for skill in required_skills if skill.lower() not in resume_set]

    return {"matched_skills": matched, "missing_skills": missing}


@tool
def calculate_match_percentage(matched_count: int, total_required: int) -> float:
    """Calculate percentage of required skills matched."""

    if total_required == 0:
        return 0.0

    return round((matched_count / total_required) * 100, 2)


@tool
def create_learning_plan(missing_skills: list[str]) -> str:
    """Create a simple learning plan for missing skills."""

    return "Focus on these skills: " + ", ".join(missing_skills)


tools = [calculate_skill_gap, calculate_match_percentage, create_learning_plan]


# 3. Initialize LLM
llm = ChatOllama(model="llama3.2", temperature=0)

llm_with_tools = llm.bind_tools(tools)


# 4. Define chatbot node
def chatbot(state: AgentState):

    response = llm_with_tools.invoke(state["messages"])

    return {"messages": [response]}


# 5. Build graph
builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")

builder.add_conditional_edges("chatbot", tools_condition)

builder.add_edge("tools", "chatbot")


# 6. Add checkpointing
checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


# 7. Configure thread
config = {"configurable": {"thread_id": "interview_001"}}


# 8. Invoke graph
result = graph.invoke(
    {"messages": [HumanMessage(content="""
                My resume skills are Python, SQL and React.

                The job requires Python, SQL, LangGraph and Docker.

                Find my skill gaps and create a learning plan.
                """)]},
    config=config,
)


# 9. Display response
for message in result["messages"]:
    print(f"\n{message.type.upper()}:")
    print(message.content)

result2 = graph.invoke(
    {"messages": [HumanMessage(content="What skills were missing from my resume?")]},
    config=config,
)

print("\nSECOND INVOCATION:")

for message in result2["messages"]:
    print(message.type.upper(), message.content)
