from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import Groq

app = FastAPI()
client = Groq(api_key="API_KEY")
chat_sessions = {}   
session_counter = 1 

class ChatRequest(BaseModel):
    role: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    tone: str = Field(..., min_length=1)
    session_id: int = None

def prompt_template_demo(role, topic, tone):
    template = f"You are a {role}. Explain {topic} in a {tone} tone."
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": template}
        ]
    )

    return response.choices[0].message.content

@app.get("/")
def health():
    return {"status": "healthy"}

@app.post("/chat")
def chat(request: ChatRequest):
    global session_counter
    if request.session_id and request.session_id in chat_sessions:
        session_id = request.session_id
    else:
        session_id = session_counter
        chat_sessions[session_id] = []
        session_counter += 1

    history = chat_sessions[session_id]
    user_message = f"You are a {request.role}. Explain {request.topic} in a {request.tone} tone."
    messages = []

    for msg in history:
        messages.append({
            "role": msg["role"],
            "content": msg["message"]
        })
    messages.append({
        "role": "user",
        "content": user_message
    })
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            temperature=0.7,
            top_p=0.7
        )

        ai_reply = response.choices[0].message.content

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    history.append({
        "role": "user",
        "message": user_message
    })

    history.append({
        "role": "assistant",
        "message": ai_reply
    })

    return {
        "session_id": session_id,
        "reply": ai_reply,
        "history": history
    }
