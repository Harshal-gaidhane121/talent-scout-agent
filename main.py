from fastapi import FastAPI

from app.api.routers import chat

app = FastAPI(title="Talent Market Scout")

app.include_router(chat.router)

 
@app.get("/health")
def health():
    return {"status": "ok"}
