from nodes import generate,retrieval,web_search,retrieval,grade_documents
from langgraph.graph import StateGraph,END,START
from state import GraphState
graph = StateGraph(state=GraphState(), start_node=START, end_node=END)
from consts import RETRIEVE,GRADE_DOCUMENTS,GENERATE,WEBSEARCH

def decide_to_generate(state: GraphState) -> GraphState:
    """
    Decides whether to generate an answer or perform a web search based on the current state.

    Args:
        state (GraphState): The current graph state containing the question and documents.

    Returns:
        GraphState: Updated state after deciding to generate an answer or perform a web search.
    """
    if state["web_search"]==True:
        return WEBSEARCH   
    else:
        return GENERATE

workflow= StateGraph(state=GraphState(), start_node=START, end_node=END)
workflow.add_node(RETRIEVE, retrieval)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEBSEARCH, web_search)\

workflow.add_edge(START, RETRIEVE)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)        
workflow.add_co