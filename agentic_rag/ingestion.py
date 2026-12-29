from dotenv import load_dotenv
from langchain_chroma import Chroma
# from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from pathlib import Path
load_dotenv()

embedding_model_name = "gemini-embedding-001"
embedding_model = GoogleGenerativeAIEmbeddings(
    model=embedding_model_name,
    api_key=os.environ.get("GOOGLE_API_KEY"),
)
persist_directory = str(Path(__file__).resolve().parent / ".chroma")

vectorstore = Chroma(
    collection_name="rag-chroma",
    persist_directory=persist_directory,
    embedding_function=embedding_model,
)
retriever = vectorstore.as_retriever()


def index_documents() -> None:
    urls = [
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
    ]

    docs = [
        UnstructuredLoader(
            web_url=url,
            chunking_strategy="basic",
            max_characters=10000 ,
        ).load()
        for url in urls
    ]
    docs_list = [item for sublist in docs for item in sublist]
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250,
        chunk_overlap=0,
    )
    doc_splits = text_splitter.split_documents(docs_list)

    Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=embedding_model,
        persist_directory=persist_directory,
    )