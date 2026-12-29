from chains.retrieval_grader import retrieval_grader
from state import GraphState
from typing import Dict, Any

def grade_documents(state: GraphState) -> Dict[str, Any]:
     """
    Determines whether the retrieved documents are relevant to the question
    If any document is not relevant, we will set a flag to run web search

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state
    """
     print("Checking relevance of retrieved documents...")
     question = state["question"]
     documents = state["documents"]
     filtered_docs=[]
     web_search=False
     for doc in documents:
          score=retrieval_grader.invoke({"question": question, "documents": doc.page_content})
          grade = score.binary_score
          if grade.lower()=="yes":
               print(f"Document is relevant to the question: {doc.metadata['source']}")
               filtered_docs.append(doc)
          else:
                print(f"Document is NOT relevant to the question: {doc.metadata['source']}")
                web_search=True
                continue

     return {
        "documents": filtered_docs,
        "web_search": web_search,
        "question": question
    }