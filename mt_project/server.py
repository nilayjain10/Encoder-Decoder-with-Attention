import os
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from utils import translate_sentence, translate_sentence_pretrained, load_metrics

app = FastAPI(title="Neural Translate API")

# Configuration
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")
STATIC_DIR = os.path.join(PROJECT_DIR, "static")

if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

class TranslationRequest(BaseModel):
    text: str
    model_type: str = "best" # "best" or "local"

@app.post("/translate")
async def translate(request: TranslationRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        if request.model_type == "best":
            result = translate_sentence_pretrained(sentence=request.text, device=device)
        else:
            result = translate_sentence(
                sentence=request.text,
                models_dir=MODELS_DIR,
                device=device,
            )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics_data():
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        return load_metrics(metrics_path)
    return {"error": "Metrics not found"}

# Serve static files
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
