import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3

st.set_page_config(
    page_title="Job & Placement Prediction Analyzer",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/placement_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()
DB_PATH = "placement_analyzer.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            cgpa REAL,
            ssc_percentage REAL,
            hsc_percentage REAL,
            internships INTEGER,
            projects INTEGER,
            aptitude_score REAL,
            communication_skills REAL,
            technical_skills REAL,
            backlogs INTEGER,
            prediction TEXT,
            probability REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_prediction(record):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_logs (
            student_name, cgpa, ssc_percentage, hsc_percentage,
            internships, projects, aptitude_score, communication_skills,
            technical_skills, backlogs, prediction, probability
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, record)
    conn.commit()
    conn.close()

init_db()

st.title("🎓 Job and Placement Prediction Analyzer")
st.markdown("Student ke academic aur skill profile ke basis par placement probability predict karein.")
st.divider()

col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📋 Student Profile Details")
    student_name = st.text_input("Student Name", placeholder="e.g., Rahul Sharma")

    c1, c2, c3 = st.columns(3)
    cgpa = c1.number_input("CGPA (0 - 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    ssc = c2.number_input("10th / SSC (%)", min_value=35.0, max_value=100.0, value=75.0, step=0.5)
    hsc = c3.number_input("12th / HSC (%)", min_value=35.0, max_value=100.0, value=72.0, step=0.5)

    c4, c5, c6 = st.columns(3)
    internships = c4.number_input("Internships", min_value=0, max_value=10, value=1, step=1)
    projects = c5.number_input("Projects Built", min_value=0, max_value=15, value=2, step=1)
    backlogs = c6.number_input("Active Backlogs", min_value=0, max_value=10, value=0, step=1)

    aptitude = st.slider("Aptitude Test Score (0 - 100)", 0.0, 100.0, 65.0, 0.5)
    comm_skills = st.slider("Communication Skills (1 - 10)", 1.0, 10.0, 6.5, 0.1)
    tech_skills = st.slider("Technical Skills (1 - 10)", 1.0, 10.0, 7.0, 0.1)

    predict_btn = st.button("🚀 Analyze & Predict Placement", type="primary")

with col2:
    st.subheader("📊 Prediction Result & Insights")

    if predict_btn:
        input_data = np.array([[
            cgpa, ssc, hsc, internships, projects,
            aptitude, comm_skills, tech_skills, backlogs
        ]])
        input_scaled = scaler.transform(input_data)

        pred_class = model.predict(input_scaled)[0]
        pred_prob = round(model.predict_proba(input_scaled)[0][1] * 100, 2)
        status_label = "Placed" if pred_class == 1 else "Not Placed"

        if pred_class == 1:
            st.success(f"### ✅ High Chance of Placement! ({pred_prob}%)")
        else:
            st.error(f"### ⚠️ Low Chance of Placement ({pred_prob}%)")

        st.progress(int(pred_prob))

        st.markdown("#### 💡 Profile Improvement Recommendations:")
        tips = []
        if backlogs > 0:
            tips.append(f"- *Backlogs Clear Karein:* {backlogs} backlog(s) placement probability ko kam kar rahe hain.")
        if internships == 0:
            tips.append("- *Internship Add Karein:* Kam se kam 1-2 internships karne se selection chance tezi se badhta hai.")
        if tech_skills < 6.5:
            tips.append("- *Technical Skills Improve Karein:* Coding/DSA aur core skills ko 7+ level tak le jayein.")
        if comm_skills < 6.0:
            tips.append("- *Communication Practice:* Mock interviews aur group discussions par dhyan dein.")
        if cgpa < 7.0:
            tips.append("- *CGPA Boost:* Companies ke eligibility cutoff clear karne ke liye 7.0+ CGPA maintain karein.")

        if tips:
            for tip in tips:
                st.write(tip)
        else:
            st.info("Aapka profile strong hai! Interview preparation aur resume polishing par focus karein.")

        name_to_save = student_name.strip() if student_name.strip() else "Anonymous Student"
        save_prediction((
            name_to_save, cgpa, ssc, hsc, internships, projects,
            aptitude, comm_skills, tech_skills, backlogs, status_label, pred_prob
        ))
        st.toast("Record SQLite database mein save ho gaya!", icon="💾")

st.divider()
st.subheader("🗄️ Recent Student Predictions (SQLite Database)")
conn = sqlite3.connect(DB_PATH)
logs_df = pd.read_sql_query("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 10", conn)
conn.close()

if not logs_df.empty:
    st.dataframe(logs_df)
else:
    st.caption("Abhi tak koi prediction log nahi hua hai. Upar form bhar kar test karein.")
