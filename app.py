import os;
from fastapi import FastAPI, Body
from pydantic import BaseModel
from huggingface_hub import InferenceClient

# Initialize FastAPI app
app = FastAPI()

# Initialize Hugging Face client
HF_TOKEN = os.getenv("HF_TOKEN")

# HuggingFaceH4/zephyr-7b-beta (fast + free credits)
# mistralai/Mistral-7B-Instruct-v0.2

# Request schema
class ChatRequest(BaseModel):
    model: str                 # <-- frontend sends model name here
    messages: list             # [{"role": "user", "content": "msg"}]

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/chat")
async def chat(request: ChatRequest):
    # Create client dynamically with provided model
    client = InferenceClient(
        model=request.model,
        token=HF_TOKEN,
        provider="auto"
    )

    response = client.chat_completion(messages=request.messages)
    return {"reply": response.choices[0].message["content"]}