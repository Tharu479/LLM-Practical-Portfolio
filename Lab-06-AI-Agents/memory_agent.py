import sqlite3

conn = sqlite3.connect("memory.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS memory(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    information TEXT
)
""")

conn.commit()

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    if user_input.lower().startswith("my name is"):

        cursor.execute(
            "INSERT INTO memory (information) VALUES (?)",
            (user_input,)
        )

        conn.commit()

        print("Agent: I will remember that.")

    elif "what is my name" in user_input.lower():

        cursor.execute(
            "SELECT information FROM memory ORDER BY id DESC LIMIT 1"
        )

        result = cursor.fetchone()

        if result:
            print("Agent:", result[0])
        else:
            print("Agent: I don't know your name.")

    else:
        print("Agent: I didn't understand.")