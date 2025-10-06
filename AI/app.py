import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from AI import generate_response
from retriever import retrieving
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class RequestModel(BaseModel):
    user_input: str

@app.post("/generate")
def generate(request: RequestModel):
    user_text = request.user_input
    docs = retrieving(user_text)
    context = "\n\n".join([d.page_content for d in docs]) if docs else ""
    generated_text = generate_response(user_text, context)
    return {"response": generated_text}

@app.post("/retrieve")
def retrieve_publication(request: RequestModel):
    query = request.user_input
    retrieved_publications = retrieving(query)
    return {"documents": retrieved_publications}

if __name__ == "__main__":
    uvicorn.run(app, port=8000)

