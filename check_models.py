import os
from groq import Groq
from dotenv import load_dotenv

# Carrega a API Key do seu .env
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
models = client.models.list()

print("Modelos atualmente disponíveis na sua conta Groq:\n")
for model in models.data:
    print(f"- {model.id}")
