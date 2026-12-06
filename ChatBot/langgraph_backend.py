from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated,Literal
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage 
from pydantic import BaseModel,Field
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages


model = ChatOllama(
    model="qwen3.5:4b",
    temperature=0,
    num_ctx=4096,
    reasoning=False  # Keeps responses fast and clean without hidden thinking tags
)

class ChatState(TypedDict):
    message:Annotated[list[BaseMessage],add_messages]

def chat_with_bot(state:ChatState):
    #stake user query from state
    message=state["message"]

    #send to llm 
    response=model.invoke(message)


    #response store state
    return {"message":response}


checkpointer=MemorySaver()
graph=StateGraph(ChatState)

#adding nodes
graph.add_node("chat_with_bot",chat_with_bot)


#add edges
graph.add_edge(START,"chat_with_bot")
graph.add_edge("chat_with_bot",END)
chatbot=graph.compile(checkpointer=checkpointer)


