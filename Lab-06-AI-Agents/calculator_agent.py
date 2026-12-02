from langchain_ollama import ChatOllama
import subprocess

llm = ChatOllama(model="llama3.2:3b")

print("Calculator Agent Started!")
print("Type 'exit' to quit.")

while True:

    query = input("\nEnter calculation: ")

    if query.lower() == "exit":
        break

    prompt = f"""
    Calculate the following expression and return only the answer:

    {query}
    """

    response = llm.invoke(prompt)

    print("Result:", response.content)

    subprocess.Popen("calc.exe")