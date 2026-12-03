# Lab 06 - Building a Tool-Using AI Agent with Ollama

## Objective

To develop intelligent AI agents using Ollama and LangChain that can interact with external tools, maintain memory, and retrieve information from a knowledge base using Retrieval-Augmented Generation (RAG).

---

## Tools and Technologies

- Python
- Ollama
- LangChain
- SQLite
- ChromaDB
- Llama 3.2 3B
- Qwen3 Embedding 0.6B

---

## Part A - Calculator Agent

### Objective

Build an AI agent capable of performing mathematical calculations and interacting with the Windows Calculator.

### Implementation

- Verified Ollama model availability.
- Initialized Llama 3.2:3B.
- Built a calculator agent.
- Processed mathematical expressions.
- Opened Windows Calculator automatically.

### Example Test

```text
User: 100 * 5
Result: 500
```

---

## Multiple Tools Exercise

Additional tools were implemented:

### Date and Time Tool

Retrieves the current system date and time.

### Notepad Tool

Opens Windows Notepad and allows text writing.

### File Creation Tool

Creates text files with user-provided content.

### System Information Tool

Displays:

- Operating System
- Processor Information
- Available RAM

### Results

All tools executed successfully.

---

## Part B - Memory Agent

### Objective

Enable the AI agent to remember previous user information.

### Technology Used

- SQLite Database

### Features

- Store user information.
- Retrieve stored information.
- Maintain conversational context.

### Example

```text
User: My name is Alex
Agent: I will remember that.

User: What is my name?
Agent: My name is Alex
```

---

## Part C - RAG Powered AI Agent

### Objective

Combine AI Agent capabilities with Retrieval-Augmented Generation (RAG).

### Components

- Calculator Tool
- Memory Tool
- RAG Search Tool

### RAG Architecture

University Documents
→ Chunking
→ Embeddings
→ ChromaDB
→ Retrieval
→ Llama 3.2
→ Answer Generation

### Features

- Retrieves relevant information from university documents.
- Generates context-aware responses.
- Uses the RAG implementation developed in Lab 05.

### Example Query

```text
What are the admission requirements?
```

The agent retrieves relevant information from the university handbook and generates an answer using the retrieved context.
## Google Calendar Setup

- Enabled the Google Calendar API in Google Cloud.
- Configured a Google OAuth desktop client and saved its credentials as `credentials.json`.
- Installed the Google Calendar Python libraries in the `agent_env` virtual environment.
- Ran `quickstart.py` and completed Google sign-in and authorization.
- Retrieved upcoming events. The script reported: **No upcoming events found.**






---

## Conclusion

A tool-using AI agent was successfully developed using Ollama and LangChain. The system can perform calculations, access operating system tools, remember user information using SQLite, and retrieve knowledge from university documents through a RAG pipeline.
