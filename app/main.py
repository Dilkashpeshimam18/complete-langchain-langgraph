from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from app.agent import graph

app = FastAPI(title="LangGraph AI Interview Agent", version="1.0.0")


class ChatRequest(BaseModel):
    message: str
    thread_id: str


@app.get("/")
def home():
    return {"status": "running", "message": "LangGraph API is ready"}


@app.post("/chat")
def chat(request: ChatRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=request.message)]}, config=config
    )

    return {"thread_id": request.thread_id, "response": result["messages"][-1].content}
