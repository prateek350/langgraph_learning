from agentic_rag.ingestion import retriever
from agentic_rag.graph.state import GraphState
from typing import Dict, Any

def retrieve_documents(state: GraphState)->Dict[str, Any]:
    """
    Retrieves documents based on the question in the graph state.

    Args:
        state (GraphState): The current state of the graph. 
        """
    print("---RETRIEVE---")
    question = state["question"]

    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}
    