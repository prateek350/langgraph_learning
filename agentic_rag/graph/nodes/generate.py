from chains.generation_chain import generation_chain
from state import GraphState
from typing import Dict, Any

def generate_answer(state: GraphState) -> Dict[str, Any]:
    """
    Generates an answer based on the question and retrieved documents in the graph state.

    Args:
        state (GraphState): The current graph state containing the question and documents.

    Returns:
        GraphState: Updated state with the generated answer.
    """
    print("Generating answer...")
    question = state["question"]
    documents = state["documents"]
    context = "\n".join(doc.page_content for doc in documents)
    answer = generation_chain.invoke({"question": question, "context": context})
    return {"answer": answer, "question": question, "documents": documents}