import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

# Page settings
st.set_page_config(
    page_title="University Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

.stTextInput > div > div > input {
    border-radius: 10px;
}

.answer-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #eef6ff;
    border-left: 5px solid #1f77b4;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🎓 University Knowledge Assistant")
st.markdown("Ask questions about your uploaded university documents.")

# Load models
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(
    model="llama3.2:3b"
)

# Question box
question = st.text_input(
    "💬 Ask a question",
    placeholder="Example: What are the admission requirements?"
)

# Answer section
if question:

    with st.spinner("🔍 Searching documents..."):

        docs = retriever.invoke(question)

        context = "\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
        Answer using only the context below.

        Context:
        {context}

        Question:
        {question}
        """

        response = llm.invoke(prompt)

        st.markdown("### ✅ Answer")

        st.markdown(
            f"""
            <div class="answer-box">
            {response.content}
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander("📄 Retrieved Context"):
            st.write(context)