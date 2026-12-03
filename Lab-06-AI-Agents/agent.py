import ast
import operator
import os
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------- Helper functions ----------

def focus_window(title, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        windows = gw.getWindowsWithTitle(title)
        if windows:
            try:
                if windows[0].isMinimized:
                    windows[0].restore()
                windows[0].activate()
            except Exception:
                pass
            time.sleep(0.5)
            active = gw.getActiveWindow()
            if active and title in active.title:
                return True
        time.sleep(0.3)
    return False


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expression):
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise ValueError("Only numbers and + - * / are supported")
    return walk(ast.parse(expression, mode="eval").body)


# ---------- Tools ----------

@tool
def open_calculator(expression: str) -> str:
    """Perform a math calculation with numbers in Windows Calculator. Example: 25*4. Not for dates."""
    expression = expression.replace("×", "*").replace("x", "*").replace("÷", "/")
    try:
        result = safe_eval(expression)
    except Exception as e:
        return f"Calculation error: {e}"

    subprocess.Popen("calc.exe")
    if not focus_window("Calculator"):
        return f"Result is {result} (could not focus Calculator)"

    pyautogui.press("esc")
    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")
    return f"Result of {expression} is {result}"


@tool
def get_date_time() -> str:
    """Get today's date and the current time. Use for any question about date, day or time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@tool
def write_in_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text."""
    subprocess.Popen("notepad.exe")
    if not focus_window("Notepad"):
        return "Could not focus Notepad."
    pyautogui.hotkey("ctrl", "n")
    time.sleep(0.5)
    pyautogui.write(text, interval=0.05)
    return f"Typed into Notepad: {text}"


@tool
def search_files(directory: str, name_or_extension: str) -> str:
    """Search a directory for files by name or extension, e.g. 'pdf' or 'report'."""
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"
    term = name_or_extension.lower().replace("*", "")
    is_extension = term.startswith(".") or term in (
        "pdf", "txt", "docx", "py", "csv", "xlsx", "pptx")
    matches = []
    for root, _, files in os.walk(directory):
        for f in files:
            name = f.lower()
            if is_extension:
                found = name.endswith("." + term.lstrip("."))
            else:
                found = term in name
            if found:
                matches.append(os.path.join(root, f))
    if not matches:
        return "No matching files found."
    return f"Found {len(matches)} file(s). First 20:\n" + "\n".join(matches[:20])


@tool
def create_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given content inside a directory."""
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"
    path = Path(directory) / Path(filename).name
    if path.exists():
        return f"File already exists, not overwritten: {path}"
    path.write_text(content, encoding="utf-8")
    return f"Created {path}"


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor and memory."""
    memory = psutil.virtual_memory()
    return (f"OS: {platform.system()} {platform.release()}\n"
            f"Processor: {platform.processor()}\n"
            f"Total RAM: {memory.total / 1024**3:.1f} GB\n"
            f"Available RAM: {memory.available / 1024**3:.1f} GB")


# ---------- Register tools ----------

tools = [open_calculator, get_date_time, write_in_notepad,
         search_files, create_file, get_system_info]
tool_map = {t.name: t for t in tools}

SYSTEM_PROMPT = (
    "You are an assistant with tools. Pick the tool that matches the request:\n"
    "- math with numbers: open_calculator\n"
    "- date, day or time: get_date_time\n"
    "- writing in Notepad: write_in_notepad\n"
    "- finding files: search_files\n"
    "- creating a file: create_file\n"
    "- computer specifications: get_system_info\n"
    "Use open_calculator only for math. After a tool runs, report its result."
)


# ---------- Tool routing ----------

def select_tools(question):
    """Narrow the tool choices by keyword so the small model picks correctly."""
    q = question.lower()
    rules = [
        (r"\bnotepad\b", write_in_notepad),
        (r"\bcreate\b", create_file),
        (r"\b(find|search)\b", search_files),
        (r"\b(specifications|specs|system|computer)\b", get_system_info),
        (r"\b(date|time|day)\b", get_date_time),
        (r"\bcalculate\b|\d\s*[-+*/×÷x]\s*\d", open_calculator),
    ]
    for pattern, chosen in rules:
        if re.search(pattern, q):
            return [chosen]
    return tools


# ---------- Agent execution loop ----------

def run_agent(question):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    selected = llm.bind_tools(select_tools(question))

    for _ in range(5):
        response = selected.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many tool calls."


if __name__ == "__main__":
    print("Agent ready (updated version). Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            print("Agent:", run_agent(question))
