# Final Portuguese Grade Predictor

Streamlit app for the Introduction to Machine Learning final exam (Team 5: Myngbay Ramazan, Korganbek Nurassyl).

The app predicts a student's final Portuguese grade **G3** (0–20) from earlier grades G1 and G2, past failures, study time, absences and background details. It uses our final Week 3 model: Linear Regression in a scikit-learn Pipeline (StandardScaler for numeric features, one-hot encoding for categorical features).

| Metric (130 test students) | Value |
|---|---|
| RMSE | 1.2232 |
| MAE | 0.7839 |
| R² | 0.8466 |
| 5-fold CV R² | 0.8377 ± 0.0421 |

Data: UCI Student Performance dataset, `student-por.csv`, 649 students (Cortez, 2008, https://doi.org/10.24432/C5TG7T).

## Files

- `app.py` – the Streamlit app (loads `model.joblib`, never retrains)
- `model.joblib` – the saved trained pipeline
- `features.py` – the three engineered features (`absences_log`, `alc_total`, `parent_edu`) used by both training and the app
- `train_model.py` – trains the model once and saves `model.joblib`
- `student-por.csv` – the dataset
- `requirements.txt` – library versions (scikit-learn 1.9.1, same as the training notebook)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
