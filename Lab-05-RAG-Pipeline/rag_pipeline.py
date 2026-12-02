from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="llama3.2:3b")

while True:
    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
    Answer the question using only the context below.

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)