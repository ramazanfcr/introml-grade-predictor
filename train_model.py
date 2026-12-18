"""Train the final Week 3 model once and save it to model.joblib.

Run:  python train_model.py
The app only loads model.joblib; it never retrains.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import add_features

df = pd.read_csv("student-por.csv", sep=";")
df = add_features(df)

y = df["G3"]
X = df.drop(columns="G3")

# Same column groups as in the Week 3 notebook
NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2",
    "absences_log", "alc_total", "parent_edu",
]
CATEGORICAL = [
    "school", "sex", "address", "Pstatus", "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic",
]
BINARY = ["famsize"]  # already 0/1, not scaled (as in Week 3)

X = X[NUMERIC + CATEGORICAL + BINARY]

preprocess = ColumnTransformer([
    ("numeric", StandardScaler(), NUMERIC),
    # drop="first" = pd.get_dummies(drop_first=True) from the notebook
    ("categorical", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL),
    ("binary", "passthrough", BINARY),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("regressor", LinearRegression()),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {
    "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
    "MAE": round(float(mean_absolute_error(y_test, pred)), 4),
    "R2": round(float(r2_score(y_test, pred)), 4),
    "CV_R2_mean": round(float(cv.mean()), 4),
    "CV_R2_std": round(float(cv.std()), 4),
    "n_features_after_encoding": int(model[:-1].transform(X_test.head(1)).shape[1]),
}
print(json.dumps(metrics, indent=2))

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
