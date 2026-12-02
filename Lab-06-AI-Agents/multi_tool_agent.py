from datetime import datetime
import subprocess
import os
import platform
import psutil

# Date and Time Tool
def get_datetime():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Notepad Tool
def open_notepad():
    subprocess.Popen("notepad.exe")
    return "Notepad opened successfully!"

# File Creation Tool
def create_file():
    with open("test.txt", "w") as f:
        f.write("Hello World")
    return "test.txt created successfully!"

# System Information Tool
def get_system_info():
    return f"""
OS: {platform.system()}
Processor: {platform.processor()}
RAM: {round(psutil.virtual_memory().total/(1024**3),2)} GB
"""

print("Date & Time:")
print(get_datetime())

print("\nFile Creation:")
print(create_file())

print("\nSystem Information:")
print(get_system_info())

print("\nNotepad:")
print(open_notepad())