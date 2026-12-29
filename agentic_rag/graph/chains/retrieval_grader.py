from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

llm=ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GOOGLE_API_KEY"),
)

class GradeDocuments(BaseModel):
    """Binary score for relevance of documents retrieved for the question from retrieval."""
    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document is relevant: 'yes' or 'no'."
    )

structured_llm_grader = llm.with_structured_output(GradeDocuments)

system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("user", "Question: {question}\n\n Retrieved Documents: {documents}")
    ]
)

retrieval_grader=grade_prompt|structured_llm_grader