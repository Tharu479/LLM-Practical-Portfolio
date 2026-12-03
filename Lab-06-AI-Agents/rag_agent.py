import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import open_calculator
from memory_agent import extract_and_save, init_db, llm, search_student_memory
from rag import build_index, search_university_knowledge

tools = [open_calculator, search_student_memory, search_university_knowledge]
tool_map = {t.name: t for t in tools}

SYSTEM_PROMPT = (
    "You are a university assistant. When a tool returns information, answer only "
    "from that information. If the answer is not there, say you do not know. "
    "For greetings or statements, reply briefly."
)
history = []  # short-term memory


def select_tools(question):
    q = question.lower().strip()
    if re.search(r"\bcalculate\b|\d\s*[-+*/×÷x]\s*\d", q):
        return [open_calculator]
    university = (r"\b(university|library|exams?|attendance|deadlines?|submissions?|"
                  r"lectures?|registration|fees?|policy)\b")
    if re.search(university, q):
        return [search_university_knowledge]
    is_question = q.endswith("?") or q.startswith(("what", "who", "when", "where", "how", "tell"))
    if is_question and re.search(r"\bmy\b|\bam i\b|\bdo i\b|about me", q):
        return [search_student_memory]
    if is_question:
        return [search_university_knowledge]
    return []


def run_agent(question):
    extract_and_save(question)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *history,
                HumanMessage(content=question)]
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

        # Answer with a direct prompt (as in Lab 5): the small model
        # otherwise tends to ignore the tool result
        found = "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage))
        prompt = ("Answer the user's question in one or two sentences using the "
                  "information below. Facts such as 'name: ...' describe the user.\n\n"
                  f"Information:\n{found}\n\nQuestion: {question}\nAnswer:")
        answer = llm.invoke(prompt).content
        break

    history.extend([HumanMessage(content=question), AIMessage(content=answer)])
    del history[:-10]
    return answer


if __name__ == "__main__":
    init_db()
    build_index()
    print("RAG UNIVERSITY AGENT (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            print("Agent:", run_agent(question))
