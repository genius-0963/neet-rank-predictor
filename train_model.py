import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

data = pd.read_csv("data/neet_marks_vs_rank.csv")
X = data[["Marks"]]
y = data["Rank"]

model = LinearRegression()
model.fit(X, y)

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/rank_predictor.pkl")
print("✅ Model trained and saved.")
