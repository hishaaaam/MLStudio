import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Any, List

from src.predict import predict_single, load_model
from src.evaluation import evaluate_regression, evaluate_classification
from src.train import load_data, build_pipeline, train_and_save_model

app = FastAPI(title="AI ML Workbench API", version="1.0.0")

# Mount static files
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

@app.get("/", response_class=FileResponse)
async def serve_home():
    return os.path.join(frontend_dir, "index.html")

@app.get("/model", response_class=FileResponse)
async def serve_model():
    return os.path.join(frontend_dir, "model.html")

class PredictionRequest(BaseModel):
    use_case: str
    features: Dict[str, float]

@app.post("/api/predict")
async def api_predict(request: PredictionRequest):
    try:
        pred, prob = predict_single(request.use_case, request.features)
        
        # Convert NumPy types to native Python types for JSON serialization
        if hasattr(pred, 'item'): pred = pred.item()
        if hasattr(prob, 'item'): prob = prob.item()
            
        result = {"prediction": pred}
        if prob is not None:
            result["probability"] = prob
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/evaluate/{use_case}")
async def api_evaluate(use_case: str):
    try:
        _, X_test, _, y_test = load_data(use_case)
        model = load_model(use_case)
        y_pred = model.predict(X_test)
        
        if use_case in ["house_prices", "student_scores"]:
            metrics, fig = evaluate_regression(y_test, y_pred)
            return {
                "type": "regression",
                "metrics": metrics,
                "plot_json": json.loads(fig.to_json())
            }
        else:
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics, fig_cm, fig_roc = evaluate_classification(y_test, y_pred, y_prob)
            return {
                "type": "classification",
                "metrics": metrics,
                "cm_json": json.loads(fig_cm.to_json()),
                "roc_json": json.loads(fig_roc.to_json()) if fig_roc else None
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
