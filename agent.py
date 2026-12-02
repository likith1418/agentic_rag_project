import os
from typing import TypedDict, List
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "./chroma_db"
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
web_search = DuckDuckGoSearchRun()

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)

class AgentState(TypedDict):
    question: str
    documents: List[str]
    relevance: str
    generation: str
    source: str

def retrieve_node(state: AgentState):
    if not os.path.exists(DB_DIR):
        return {"documents": [], "source": "Local Knowledge Base (Empty)"}
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name="rag_collection"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(state["question"])
    return {"documents": [d.page_content for d in docs], "source": "Local Knowledge Base (PDFs)"}

def grade_documents_node(state: AgentState):
    question = state["question"]
    docs = "\n\n".join(state["documents"])
    if not docs.strip():
        return {"relevance": "no"}

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict grader assessing if retrieved documents contain information to answer a user question. Reply with ONLY the single word 'yes' or 'no'."),
        ("human", "Retrieved documents:\n{docs}\n\nUser question: {question}")
    ])
    chain = prompt | llm
    result = chain.invoke({"docs": docs, "question": question})
    text_output = extract_text(result.content).strip().lower()
    decision = "yes" if "yes" in text_output else "no"
    return {"relevance": decision}

def web_search_node(state: AgentState):
    search_results = web_search.invoke(state["question"])
    return {"documents": [search_results], "source": "Web Search Fallback (DuckDuckGo)"}

def generate_node(state: AgentState):
    context = "\n\n".join(state["documents"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user's question clearly using ONLY the provided context. If unsure, say so."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": state["question"]})
    return {"generation": extract_text(response.content)}

def decide_next_step(state: AgentState):
    return "generate" if state["relevance"] == "yes" else "web_search"

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade", grade_documents_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges("grade", decide_next_step, {"generate": "generate", "web_search": "web_search"})
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

agent_app = workflow.compile()