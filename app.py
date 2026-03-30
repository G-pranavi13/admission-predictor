import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

ADMIT_CSV = "Admission_Predict.csv"          
UNI_CSV = "Univeristy_Admission_Profiles.csv"

# Load data and train model
df = pd.read_csv(ADMIT_CSV)
uni_df = pd.read_csv(UNI_CSV)

features = ["GRE Score", "TOEFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]
X = df[features]
y = df["Chance of Admit "]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LinearRegression()
model.fit(X_scaled, y)

# Page config
st.set_page_config(page_title="Admission Predictor", layout="centered")

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #1a0533 0%, #2d1b69 40%, #1a0533 100%);
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Hide +/- spin buttons on number inputs */
    input[type="number"]::-webkit-inner-spin-button,
    input[type="number"]::-webkit-outer-spin-button {
        -webkit-appearance: none;
        margin: 0;
    }
    input[type="number"] { -moz-appearance: textfield; }
    
    /* Style number inputs */
    .stNumberInput input {
        background: rgba(255, 255, 255, 0.85) !important;
        border: 1px solid rgba(139, 92, 246, 0.4) !important;
        color: #000000 !important;
        border-radius: 10px !important;
        font-size: 16px !important;
        padding: 10px 14px !important;
    }
    .stNumberInput label {
        color: #c4b5fd !important;
        font-weight: 600 !important;
        font-size: 15px !important;
    }
    
    /* Style selectbox */
    .stSelectbox label {
        color: #c4b5fd !important;
        font-weight: 600 !important;
        font-size: 15px !important;
    }
    .stSelectbox > div > div {
        background: rgba(139, 92, 246, 0.15) !important;
        border: 1px solid rgba(139, 92, 246, 0.4) !important;
        color: #e2d6ff !important;
        border-radius: 10px !important;
    }
    
    /* Hide +/- step buttons completely */
    .stNumberInput button {
        display: none !important;
    }
    
    div[data-testid="stVerticalBlock"] > div { gap: 0.6rem; }
    
    h1, h2, h3 { color: #e2d6ff !important; }
    p, span, li { color: #c4b5fd; }
    
    .result-card {
        background: rgba(139, 92, 246, 0.12);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 20px;
        padding: 40px 30px;
        text-align: center;
        margin: 10px 0;
    }
    .pct-big {
        font-size: 72px;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .accept-badge {
        display: inline-block;
        background: linear-gradient(135deg, #34d399, #059669);
        color: #fff;
        padding: 8px 24px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 18px;
        margin-top: 16px;
    }
    .reject-badge {
        display: inline-block;
        background: linear-gradient(135deg, #f97316, #dc2626);
        color: #fff;
        padding: 8px 24px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 18px;
        margin-top: 16px;
    }
    .encourage-text {
        color: #c4b5fd;
        font-size: 15px;
        margin-top: 14px;
        line-height: 1.6;
    }
    .uni-card {
        background: rgba(139, 92, 246, 0.12);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 10px;
    }
    .uni-name { color: #e2d6ff; font-weight: 700; font-size: 16px; }
    .uni-country { color: #a78bfa; font-size: 13px; margin-top: 4px; }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #a78bfa) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 0 !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# Session state
if "show_result" not in st.session_state:
    st.session_state.show_result = False
if "probability" not in st.session_state:
    st.session_state.probability = 0.0

# Header
st.markdown("<h1 style='text-align:center; font-size:36px; margin-bottom:2px;'>🎓 Admission Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:15px; margin-bottom:20px;'>Enter your scores to predict admission chances & get top university recommendations</p>", unsafe_allow_html=True)

if not st.session_state.show_result:
    # INPUT FORM
    st.markdown("<h3>📋 Your Academic Profile</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        gre_val = st.number_input("GRE Score", min_value=260, max_value=340, value=300, step=1)
        toefl_val = st.number_input("TOEFL Score", min_value=0, max_value=120, value=95, step=1)
        rating_val = st.number_input("University Rating", min_value=1, max_value=5, value=3, step=1)
    with col2:
        sop_val = st.number_input("SOP Strength", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
        lor_val = st.number_input("LOR Strength", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
        cgpa_val = st.number_input("CGPA (out of 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    
    research_val = st.selectbox("Research Experience", ["No", "Yes"])
    research_num = 1 if research_val == "Yes" else 0
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🔮 Predict My Chances"):
        student = np.array([[gre_val, toefl_val, rating_val, sop_val, lor_val, cgpa_val, research_num]])
        student_df = pd.DataFrame(student, columns=features)
        student_scaled = scaler.transform(student_df)
        prob = float(model.predict(student_scaled)[0])
        prob = max(0.0, min(prob, 1.0))
        
        st.session_state.probability = prob
        st.session_state.gre = gre_val
        st.session_state.toefl = toefl_val
        st.session_state.cgpa = cgpa_val
        st.session_state.show_result = True
        st.rerun()

else:
    # RESULTS
    prob = st.session_state.probability
    pct = round(prob * 100, 1)
    accepted = prob >= 0.75
    
    if st.button("← Back"):
        st.session_state.show_result = False
        st.rerun()
    
    # Percentage + Decision
    if accepted:
        st.markdown(f"""
        <div class="result-card">
            <div class="pct-big">{pct}%</div>
            <div class="accept-badge">✅ Admission Prediction: Can be Accepted</div>
            <p class="encourage-text">
                🎉 Amazing work! Your academic profile is truly impressive.<br>
                You have a strong chance of getting admitted — keep believing in your potential and aim even higher!
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card">
            <div class="pct-big">{pct}%</div>
            <div class="reject-badge">⚠️ Admission Prediction: Can be Rejected</div>
            <p class="encourage-text">
                💪 Don't lose confidence — every student's journey is unique.<br>
                Keep working hard, improve your scores, and remember that the right opportunity is waiting for you!
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Top 3 Universities
    # Top 3 Universities (only if probability >= 0.60)
    if prob >= 0.60:

        gre = st.session_state.gre
        toefl = st.session_state.toefl
        cgpa = st.session_state.cgpa

        cgpa_4 = cgpa * 4.0 / 10.0
        eligible = uni_df[
            (uni_df["Min_TOEFL"] <= toefl + 5) &
            (uni_df["Typical_GPA"] <= cgpa_4 + 0.3)
        ].copy()

        # Sort and pick top 3
        eligible = eligible.sort_values(
            by=["Typical_GPA", "Min_TOEFL"],
            ascending=False
        ).head(3)

        st.markdown("<h3 style='margin-top:24px;'>🏛️ Recommended Universities</h3>", unsafe_allow_html=True)
        
        for _, row in eligible.iterrows():
            uni_name = row['University']
    
            # Create Google search link
            search_url = f"https://www.google.com/search?q={uni_name.replace(' ', '+')}+university"

            st.markdown(f"""
            <div class="uni-card">
                <div class="uni-name">{uni_name}</div>
                <div class="uni-country">📍 {row['Country']}</div>
                <a href="{search_url}" target="_blank" style="color:#a78bfa;">
                    🔗 View Details
                </a>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <p class="encourage-text" style="text-align:center; margin-top:20px;">
        🌱 Your current profile shows that there is room for improvement.<br><br>

        📈 Focus on strengthening key areas like GRE, TOEFL, and CGPA to increase your chances.<br>
        Even small improvements in these scores can make a significant difference.<br><br>

        💡 Remember, this is just a phase — not the final outcome.<br>
        Stay consistent, work smart, and believe in your progress.<br><br>

        ✨ Don't feel stressed — every student improves with time and effort.<br>
        Your opportunity will come with the right preparation.
        </p>
        """, unsafe_allow_html=True)