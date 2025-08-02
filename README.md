# NEET Rank Predictor

A machine learning service that predicts NEET ranks based on scores or OMR sheet analysis.

## Features

- Score-based rank prediction
- OMR sheet analysis and evaluation
- Detailed results with score breakdown
- Modern web interface

## Installation

1. Clone the repository
2. Create a virtual environment (optional but recommended):
   ```
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Start the server:
   ```
   uvicorn main:app --reload
   ```
2. Open your browser and navigate to `http://localhost:8000`

## Pages

- **Home**: Overview of the service
- **Predict Rank**: Enter your NEET score to get a rank prediction
- **Upload OMR**: Upload an OMR sheet image for analysis and rank prediction

## Technical Details

- Built with FastAPI
- Uses scikit-learn for the prediction model
- OpenCV for OMR sheet processing
- Jinja2 templates for the web interface

## Data

The prediction model is trained on historical NEET marks vs. rank data located in `data/neet_marks_vs_rank.csv`.

## License

MIT