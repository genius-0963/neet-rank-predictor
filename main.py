from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import joblib
import numpy as np
import cv2
import os

app = FastAPI(title="NEET Rank Predictor")

# Set up templates
templates = Jinja2Templates(directory="templates")

# Create templates directory if it doesn't exist
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load rank predictor model
model = joblib.load("model/rank_predictor.pkl")

# Load NEET Answer Key from backend
ANSWER_KEY = {
    1: 'A', 2: 'C', 3: 'B', 4: 'D', 5: 'A', 6: 'B', 7: 'C', 8: 'D', 9: 'B', 10: 'A'
    # Add all 180 entries here or load from file
}

BUBBLE_OPTIONS = ['A', 'B', 'C', 'D']

class ScoreInput(BaseModel):
    score: int

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request):
    return templates.TemplateResponse("predict.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict_form(request: Request, score: int = Form(...)):
    prediction = model.predict(np.array([[score]]))
    predicted_rank = int(prediction[0])
    return templates.TemplateResponse(
        "predict.html", 
        {"request": request, "score": score, "predicted_rank": predicted_rank, "submitted": True}
    )

@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})

@app.post("/predict-rank")
def predict_rank(data: ScoreInput):
    prediction = model.predict(np.array([[data.score]]))
    return {"predicted_rank": int(prediction[0])}

@app.post("/upload-omr", response_class=HTMLResponse)
async def upload_omr(request: Request, file: UploadFile = File(...)):
    temp_path = "temp_omr.png"
    with open(temp_path, "wb") as f:
        f.write(file.file.read())

    img = cv2.imread(temp_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY_INV)

    bubble_radius = 10
    spacing_x = 40
    spacing_y = 40
    start_x = 100
    start_y = 150

    num_questions = 10
    responses = {}

    for q in range(num_questions):
        y = start_y + q * spacing_y
        max_val = 0
        selected = None
        for i, opt in enumerate(BUBBLE_OPTIONS):
            x = start_x + i * spacing_x
            roi = thresh[y - bubble_radius:y + bubble_radius, x - bubble_radius:x + bubble_radius]
            val = cv2.countNonZero(roi)
            if val > max_val and val > 50:
                max_val = val
                selected = opt
        if selected:
            responses[q + 1] = selected

    os.remove(temp_path)

    total = len(ANSWER_KEY)
    correct = sum(1 for q in ANSWER_KEY if responses.get(q) == ANSWER_KEY[q])
    wrong = sum(1 for q in ANSWER_KEY if responses.get(q) and responses.get(q) != ANSWER_KEY[q])
    unattempted = total - correct - wrong
    score = correct * 4 - wrong * 1
    percentage = (score / (total * 4)) * 100

    predicted_rank = int(model.predict(np.array([[score]]))[0])

    results = {
        "correct": correct,
        "wrong": wrong,
        "unattempted": unattempted,
        "score": score,
        "percentage": round(percentage, 2),
        "predicted_rank": predicted_rank,
        "submitted": True
    }
    
    return templates.TemplateResponse("upload.html", {"request": request, **results})

@app.post("/api/upload-omr")
async def upload_omr_api(file: UploadFile = File(...)):
    # Same processing logic as above but returns JSON for API clients
    temp_path = "temp_omr.png"
    with open(temp_path, "wb") as f:
        f.write(file.file.read())

    img = cv2.imread(temp_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY_INV)

    bubble_radius = 10
    spacing_x = 40
    spacing_y = 40
    start_x = 100
    start_y = 150

    num_questions = 10
    responses = {}

    for q in range(num_questions):
        y = start_y + q * spacing_y
        max_val = 0
        selected = None
        for i, opt in enumerate(BUBBLE_OPTIONS):
            x = start_x + i * spacing_x
            roi = thresh[y - bubble_radius:y + bubble_radius, x - bubble_radius:x + bubble_radius]
            val = cv2.countNonZero(roi)
            if val > max_val and val > 50:
                max_val = val
                selected = opt
        if selected:
            responses[q + 1] = selected

    os.remove(temp_path)

    total = len(ANSWER_KEY)
    correct = sum(1 for q in ANSWER_KEY if responses.get(q) == ANSWER_KEY[q])
    wrong = sum(1 for q in ANSWER_KEY if responses.get(q) and responses.get(q) != ANSWER_KEY[q])
    unattempted = total - correct - wrong
    score = correct * 4 - wrong * 1
    percentage = (score / (total * 4)) * 100

    predicted_rank = int(model.predict(np.array([[score]]))[0])

    return {
        "correct": correct,
        "wrong": wrong,
        "unattempted": unattempted,
        "score": score,
        "percentage": round(percentage, 2),
        "predicted_rank": predicted_rank
    }