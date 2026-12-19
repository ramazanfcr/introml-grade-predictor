import joblib
import pandas as pd
import streamlit as st

from features import add_features

st.set_page_config(page_title="Final Grade Predictor", page_icon="GP")


@st.cache_resource
def load_model():
    # Saved once by train_model.py. The app never retrains the model.
    return joblib.load("model.joblib")


model = load_model()

st.title("🎓 Final Portuguese Grade Predictor")
st.write(
    "Enter a student's first- and second-period grades and some background "
    "details. The app predicts the student's **final Portuguese grade (G3)** "
    "on the 0–20 scale, using a Linear Regression model trained on the UCI "
    "Student Performance dataset (649 students)."
)

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Model:** Linear Regression (StandardScaler + one-hot encoding in a "
        "scikit-learn Pipeline)\n"
        "- **Data:** UCI Student Performance, `student-por.csv`, 649 students\n"
        "- **Test RMSE:** 1.22 grade points\n"
        "- **Test MAE:** 0.78 grade points\n"
        "- **Test R²:** 0.85 (5-fold CV R² 0.84)\n\n"
        "Team 5: Myngbay Ramazan, Korganbek Nurassyl"
    )

YES_NO = {"Yes": "yes", "No": "no"}
EDU = {
    "0 – none": 0,
    "1 – primary (up to 4th grade)": 1,
    "2 – 5th to 9th grade": 2,
    "3 – secondary": 3,
    "4 – higher education": 4,
}
STUDY = {"1 – under 2 hours": 1, "2 – 2 to 5 hours": 2, "3 – 5 to 10 hours": 3, "4 – over 10 hours": 4}
TRAVEL = {"1 – under 15 min": 1, "2 – 15 to 30 min": 2, "3 – 30 min to 1 hour": 3, "4 – over 1 hour": 4}
JOBS = ["teacher", "health", "services", "at_home", "other"]

with st.form("student"):
    st.subheader("Grades and study")
    c1, c2 = st.columns(2)
    G1 = c1.slider("First-period grade G1 (0–20)", 0, 20, 11)
    G2 = c2.slider("Second-period grade G2 (0–20)", 0, 20, 11)
    failures = c1.selectbox("Past class failures", [0, 1, 2, 3], index=0)
    studytime = STUDY[c2.selectbox("Weekly study time", list(STUDY), index=1)]
    absences = c1.number_input("Number of school absences", 0, 93, 2)
    higher = YES_NO[c2.radio("Wants higher education?", list(YES_NO), horizontal=True)]

    with st.expander("Other student details (optional, filled with the most common values)"):
        d1, d2 = st.columns(2)
        school = d1.selectbox("School", ["GP – Gabriel Pereira", "MS – Mousinho da Silveira"])[:2]
        sex = d2.selectbox("Sex", ["F", "M"])
        age = d1.number_input("Age", 15, 22, 17)
        address = d2.selectbox("Home address", ["U – urban", "R – rural"])[0]
        famsize = d1.selectbox("Family size", ["GT3 – more than 3", "LE3 – 3 or fewer"])[:3]
        Pstatus = d2.selectbox("Parents' status", ["T – living together", "A – apart"])[0]
        Medu = EDU[d1.selectbox("Mother's education", list(EDU), index=2)]
        Fedu = EDU[d2.selectbox("Father's education", list(EDU), index=2)]
        Mjob = d1.selectbox("Mother's job", JOBS, index=4)
        Fjob = d2.selectbox("Father's job", JOBS, index=4)
        reason = d1.selectbox("Reason for choosing school", ["course", "home", "reputation", "other"])
        guardian = d2.selectbox("Guardian", ["mother", "father", "other"])
        traveltime = TRAVEL[d1.selectbox("Home to school travel time", list(TRAVEL))]
        schoolsup = YES_NO[d2.radio("Extra school support", list(YES_NO), index=1, horizontal=True)]
        famsup = YES_NO[d1.radio("Family educational support", list(YES_NO), horizontal=True)]
        paid = YES_NO[d2.radio("Extra paid classes", list(YES_NO), index=1, horizontal=True)]
        activities = YES_NO[d1.radio("Extra-curricular activities", list(YES_NO), index=1, horizontal=True)]
        nursery = YES_NO[d2.radio("Attended nursery school", list(YES_NO), horizontal=True)]
        internet = YES_NO[d1.radio("Internet at home", list(YES_NO), horizontal=True)]
        romantic = YES_NO[d2.radio("In a romantic relationship", list(YES_NO), index=1, horizontal=True)]
        famrel = d1.slider("Family relationship quality (1 bad – 5 excellent)", 1, 5, 4)
        freetime = d2.slider("Free time after school (1–5)", 1, 5, 3)
        goout = d1.slider("Going out with friends (1–5)", 1, 5, 3)
        health = d2.slider("Health status (1 bad – 5 very good)", 1, 5, 4)
        Dalc = d1.slider("Workday alcohol use (1 very low – 5 very high)", 1, 5, 1)
        Walc = d2.slider("Weekend alcohol use (1 very low – 5 very high)", 1, 5, 2)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    raw = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address,
        "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
        "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
        "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
        "activities": activities, "nursery": nursery, "higher": higher,
        "internet": internet, "romantic": romantic, "famrel": famrel,
        "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
        "health": health, "absences": absences, "G1": G1, "G2": G2,
    }])
    X = add_features(raw)
    grade = float(model.predict(X)[0])
    grade = min(max(grade, 0.0), 20.0)  # grades only exist on the 0–20 scale

    st.success(f"Predicted final grade (G3): **{grade:.1f} / 20**")
    st.caption(
        f"Typical error on test students was about ±1.2 points (RMSE), so the "
        f"real grade is usually around {max(grade - 1.2, 0):.1f}–{min(grade + 1.2, 20):.1f}."
    )
    if grade < 10:
        st.warning("Below 10: in the Portuguese system this student is at risk of failing.")
