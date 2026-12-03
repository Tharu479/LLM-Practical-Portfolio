import json
import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from agent import open_calculator  # reuse Part A

llm = ChatOllama(model="llama3.2:3b", temperature=0)
extractor = ChatOllama(model="llama3.2:3b", temperature=0, format="json")
DB = "memory.db"


# ---------- Long-term memory (SQLite) ----------

def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("CREATE TABLE IF NOT EXISTS memories (key TEXT PRIMARY KEY, value TEXT)")


def save_memory(key, value):
    with sqlite3.connect(DB) as con:
        con.execute("INSERT OR REPLACE INTO memories VALUES (?, ?)", (key, value))


def extract_and_save(message):
    text = message.lower().strip()
    starts = ("what", "who", "where", "when", "how", "do ", "can ", "calculate")
    if text.endswith("?") or text.startswith(starts):
        print("[MEMORY] No new information to save.")
        return

    prompt = ("Extract personal facts the user states about themselves. "
              'Reply as JSON like {"name": "<their name>", "course": "<their course>"}. '
              "If there are none, reply {}.")
    reply = extractor.invoke([SystemMessage(content=prompt), HumanMessage(content=message)])
    try:
        facts = json.loads(reply.content)
    except json.JSONDecodeError:
        facts = {}

    saved = False
    for key, value in facts.items():
        # save only values the user really typed (blocks invented facts)
        if isinstance(value, str) and value.strip() and value.lower() in text:
            save_memory(key.lower(), value)
            print(f"[SAVED] {key}: {value}")
            saved = True
    if not saved:
        print("[MEMORY] No new information to save.")


# ---------- Tools ----------

@tool
def search_student_memory(query: str) -> str:
    """Retrieve stored information about the user, such as name, course or preferences."""
    with sqlite3.connect(DB) as con:
        rows = con.execute("SELECT key, value FROM memories").fetchall()
    if not rows:
        return "No matching memories found."
    words = query.lower().split()
    matches = [r for r in rows if any(w in f"{r[0]} {r[1]}".lower() for w in words)]
    return "\n".join(f"{k}: {v}" for k, v in (matches or rows))


tools = [open_calculator, search_student_memory]
tool_map = {t.name: t for t in tools}


def select_tools(question):
    """Offer only the tool that matches the request (none for ordinary chat)."""
    q = question.lower()
    if re.search(r"\bcalculate\b|\d\s*[-+*/×÷x]\s*\d", q):
        return [open_calculator]
    if re.search(r"\bmy\b|\bam i\b|\bdo i\b|about me", q) and (
            q.endswith("?") or q.startswith(("what", "who", "tell"))):
        return [search_student_memory]
    return []


# ---------- Agent loop ----------

SYSTEM_PROMPT = (
    "You are a student assistant. For questions about the user, use the stored "
    "memory returned by the tool. For math, use the calculator. "
    "For greetings or statements, just reply briefly."
)
history = []  # short-term memory


def run_agent(question):
    extract_and_save(question)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *history,
                HumanMessage(content=question)]  # working memory
    chosen = select_tools(question)
    model = llm.bind_tools(chosen) if chosen else llm
    answer = "Stopped: too many tool calls."

    for _ in range(5):
        response = model.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            answer = response.content
            break
        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        model = llm  # after the tool runs, just answer

    history.extend([HumanMessage(content=question), AIMessage(content=answer)])
    del history[:-10]  # keep the last 5 exchanges
    print("[SHORT-TERM MEMORY] Conversation updated.")
    return answer


if __name__ == "__main__":
    init_db()
    print("INTELLIGENT STUDENT AI AGENT (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            print("Agent:", run_agent(question))
