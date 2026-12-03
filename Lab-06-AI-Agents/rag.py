from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings

# Same embedding model and database as Lab 5
DB_FOLDER = Path(__file__).parent / "chroma_db"

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory=str(DB_FOLDER), embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def build_index():
    """The index was built by Lab 5's ingest.py, so only check that it has data."""
    count = len(vectorstore.get()["ids"])
    if count == 0:
        raise SystemExit(f"No data in {DB_FOLDER}. Copy your Lab 5 chroma_db folder "
                         "here or run ingest.py first.")
    print(f"[RAG] Loaded {count} chunks from the Lab 5 database.")


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university handbook for admission requirements, rules and policies."""
    docs = vectorstore.similarity_search(query, k=15)
    unique = list(dict.fromkeys(doc.page_content for doc in docs))  # drop repeats
    return "\n\n".join(unique[:3])
