import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# --- 1. DASHBOARD SETUP ---
st.set_page_config(page_title="AI Medical Board", page_icon="🏥", layout="wide")
st.title("🏥 AI Medical Board - Oncology Diagnostic System")
st.markdown("---")

# --- 2. WAKE THE DOCTORS UP ---
# @st.cache_resource ensures the app doesn't reload the files every single time you click a button
@st.cache_resource
def load_committee():
    return joblib.load('doctor_A.pkl'), joblib.load('doctor_B.pkl'), joblib.load('doctor_C.pkl')

doctor_A, doctor_B, doctor_C = load_committee()

# --- 3. INTERACTIVE INPUTS (Sidebar) ---
st.sidebar.header("🔬 Input Patient Lab Results")
st.sidebar.write("Adjust the top 5 most critical cell measurements:")

# Sliders for the most important features
w_perimeter = st.sidebar.slider("Worst Perimeter", min_value=50.0, max_value=250.0, value=100.0)
w_radius = st.sidebar.slider("Worst Radius", min_value=7.0, max_value=30.0, value=15.0)
w_concave_pts = st.sidebar.slider("Worst Concave Points", min_value=0.0, max_value=0.3, value=0.1)
m_concave_pts = st.sidebar.slider("Mean Concave Points", min_value=0.0, max_value=0.2, value=0.05)
w_area = st.sidebar.slider("Worst Area", min_value=185.0, max_value=4250.0, value=900.0)

# Build the complete patient profile (25 default background traits + 5 interactive traits)
patient_data = pd.DataFrame([{
    'mean radius': 14.0, 'mean texture': 19.0, 'mean perimeter': 90.0, 'mean area': 600.0,
    'mean smoothness': 0.1, 'mean compactness': 0.1, 'mean concavity': 0.1, 'mean concave points': m_concave_pts,
    'mean symmetry': 0.18, 'mean fractal dimension': 0.06, 'radius error': 0.4, 'texture error': 1.0,
    'perimeter error': 2.5, 'area error': 40.0, 'smoothness error': 0.006, 'compactness error': 0.02,
    'concavity error': 0.03, 'concave points error': 0.01, 'symmetry error': 0.015, 'fractal dimension error': 0.003,
    'worst radius': w_radius, 'worst texture': 25.0, 'worst perimeter': w_perimeter, 'worst area': w_area,
    'worst smoothness': 0.13, 'worst compactness': 0.2, 'worst concavity': 0.2, 'worst concave points': w_concave_pts,
    'worst symmetry': 0.28, 'worst fractal dimension': 0.08
}])

# --- 4. THE DIAGNOSIS LOGIC ---
if st.sidebar.button("🩺 Run AI Diagnosis"):
    
    # Get the Votes (0 = Malignant, 1 = Benign)
    vote_A = doctor_A.predict(patient_data)[0]
    vote_B = doctor_B.predict(patient_data)[0]
    vote_C = doctor_C.predict(patient_data)[0]
    
    # Get the  (Probability of being Benign)
    prob_benign_A = doctor_A.predict_proba(patient_data)[0][1] * 100
    prob_benign_B = doctor_B.predict_proba(patient_data)[0][1] * 100
    prob_benign_C = doctor_C.predict_proba(patient_data)[0][1] * 100

  # NEW FIX: Calculate the display confidence for each doctor (flip it if they voted Malignant)
    display_conf_A = prob_benign_A if vote_A == 1 else (100 - prob_benign_A)
    display_conf_B = prob_benign_B if vote_B == 1 else (100 - prob_benign_B)
    display_conf_C = prob_benign_C if vote_C == 1 else (100 - prob_benign_C)

    # Calculate the total system average
    avg_benign_prob = (prob_benign_A + prob_benign_B + prob_benign_C) / 3
    
    # Tally the votes
    votes_for_safe = vote_A + vote_B + vote_C
    is_safe = votes_for_safe >= 2

    # --- 5. THE VISUAL DASHBOARD ---
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Committee Voting Results")
        # Notice we are now using the new 'display_conf' variables!
        st.write(f"**Doctor A:** {'🟩 Benign' if vote_A == 1 else '🚨 Malignant'} *(Confidence: {display_conf_A:.1f}%)*")
        st.write(f"**Doctor B:** {'🟩 Benign' if vote_B == 1 else '🚨 Malignant'} *(Confidence: {display_conf_B:.1f}%)*")
        st.write(f"**Doctor C:** {'🟩 Benign' if vote_C == 1 else '🚨 Malignant'} *(Confidence: {display_conf_C:.1f}%)*")
        
    with col2:
        st.subheader("⚕️ Final Verdict")
        if is_safe:
            st.success(f"### DIAGNOSIS: BENIGN (Safe)\n**System Confidence:** {avg_benign_prob:.1f}%")
        else:
            st.error(f"### DIAGNOSIS: MALIGNANT (High Risk)\n**System Confidence:** {(100 - avg_benign_prob):.1f}%")

    # --- 6. THE PATIENT LOGGER ---
    # Save the data to a CSV file to act as a database
    log_entry = pd.DataFrame([{
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Worst Radius": w_radius,
        "Worst Perimeter": w_perimeter,
        "Diagnosis": "Benign" if is_safe else "Malignant",
        "Confidence": f"{avg_benign_prob:.1f}%" if is_safe else f"{(100 - avg_benign_prob):.1f}%"
    }])
    
    # If the file exists, add to it. If not, create it.
    if os.path.isfile("patient_history.csv"):
        log_entry.to_csv("patient_history.csv", mode='a', header=False, index=False)
    else:
        log_entry.to_csv("patient_history.csv", index=False)

# --- 7. DISPLAY THE LOG HISTORY ---
st.markdown("---")
st.subheader("📂 Patient Database (Live Updates)")
if os.path.isfile("patient_history.csv"):
    history_df = pd.read_csv("patient_history.csv")
    st.dataframe(history_df.tail(5)) # Show the 5 most recent patients
else:
    st.write("No patient history logged yet. Run a diagnosis to start tracking.")