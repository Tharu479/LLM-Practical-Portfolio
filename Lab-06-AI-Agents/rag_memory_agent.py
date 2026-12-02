import sqlite3

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama

# Memory database
conn = sqlite3.connect("memory.db")
cursor = conn.cursor()

# Load RAG
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

llm = ChatOllama(
    model="llama3.2:3b"
)

print("RAG Memory Agent Started!")
print("Type exit to quit.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    # Memory Tool
    if "what is my name" in question.lower():

        cursor.execute(
            "SELECT information FROM memory ORDER BY id DESC LIMIT 1"
        )

        result = cursor.fetchone()

        if result:
            print("Agent:", result[0])
        else:
            print("Agent: I don't know your name.")

        continue

    # RAG Tool
    docs = retriever.invoke(question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer only using the context below.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nAgent:")
    print(response.content)