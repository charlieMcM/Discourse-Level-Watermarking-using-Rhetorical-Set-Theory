import os
import sys
import subprocess

if not os.path.exists("venv"):
    subprocess.run([sys.executable, "-m", "venv", "venv"])

subprocess.run(["venv\\Scripts\\python.exe", "-m", "pip", "install", "--upgrade", "pip"])
subprocess.run(["venv\\Scripts\\python.exe", "-m", "pip", "install", "-r", "requirements.txt"])

print("Setup complete. Activate venv with 'venv\\Scripts\\activate'")
