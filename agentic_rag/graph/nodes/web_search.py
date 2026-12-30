from typing import Any, Dict, List, Optional
from state import GraphState
from langchain_core.documents import Document
from langchain_tavily import TavilyWebSearch
from dotenv import load_dotenv
import os
load_dotenv()

web_search_tool=TavilyWebSearch(max_results=3, api_key=os.getenv("TAVILY_API_KEY"))

def web_search(state: GraphState) -> Dict[str, Any]:
    """
    Performs a web search using the TavilyWebSearch tool based on the question in the state.

    Args:
        state (GraphState): The current graph state containing the question.

    Returns:
        Dict[str, Any]: Updated state with retrieved documents and web_search flag.
    """
    print("Performing web search...")
    question = state["question"]
    documents: List[Document] = state["documents"] if "documents" in state else None
    tavily_results = web_search_tool.invoke({"query": question})["results"]
    tavily_documents="\n".join(tavily_result['content'] for tavily_result in tavily_results)
    web_results=Document(page_content=tavily_documents, metadata={"source": "web_search"})
    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]
    return {"documents": documents, "question": question}