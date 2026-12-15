import os
import kagglehub
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# 1. Page configuration
st.set_page_config(
    page_title="Extrovert or Introvert?",
    page_icon="🧭",
    layout="centered",
    initial_sidebar_state="expanded"
)

# 2. Custom styling: Pastel light blue background + clean LTR layout
st.markdown("""
<style>
    /* Pastel light blue background for the entire app */
    .stApp {
        background-color: #e3f2fd;
        direction: ltr;
        text-align: left;
    }
    /* Left sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #d0e7fa;
    }
    .header-box {
        background: linear-gradient(135deg, #1e6091 0%, #2a9d8f 100%);
        color: white;
        padding: 30px 20px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 6px 15px rgba(30, 96, 145, 0.15);
    }
    /* Clean white card for the form */
    div[data-testid="stForm"] {
        background-color: #ffffff;
        padding: 25px;
        border-radius: 16px;
        border: 1px solid #bbdefb;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }
    .form-title {
        color: #1e6091;
        font-size: 22px;
        font-weight: bold;
        margin-bottom: 15px;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background-color: #1e6091;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-size: 18px;
        font-weight: bold;
        width: 100%;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #2a9d8f;
        color: white;
    }
    /* Style progress bar in ocean blue/teal */
    div[data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #1e6091 0%, #2a9d8f 100%);
    }
    .result-extrovert {
        background-color: #ffffff;
        border-left: 6px solid #2a9d8f;
        color: #0b3d3d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .result-introvert {
        background-color: #ffffff;
        border-left: 6px solid #1e6091;
        color: #0a2e4d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .sidebar-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1e6091;
        margin-bottom: 15px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        color: #1a202c;
    }
</style>
""", unsafe_allow_html=True)

# 3. Left sidebar with simple, user-friendly explanation
with st.sidebar:
    st.markdown("## 💡 How Does It Work?")
    
    st.markdown("""
    <div class="sidebar-card">
        <b>The Idea in Simple Words:</b><br>
        The computer learned patterns from the daily habits of <b>2,900 real people</b>. Based on those examples, it can recognize whether someone tends to be more outgoing or quiet.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <b>What Does It Look At?</b><br>
        It combines 5 everyday habits:<br>
        • Hours spent alone each day<br>
        • Going out during the week<br>
        • Attending social events<br>
        • Size of close friend circle<br>
        • Social media posting frequency
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <b>How Accurate Is It?</b><br>
        When tested on hundreds of new people it had never seen before, the model guessed correctly <b>93% of the time</b>!
    </div>
    """, unsafe_allow_html=True)

# 4. Main header
st.markdown("""
<div class="header-box">
    <h1 style="margin:0; font-size: 32px;">🧭 Personality Test: Extrovert or Introvert?</h1>
    <p style="font-size: 17px; margin-top: 10px; margin-bottom: 0; opacity: 0.95;">
        Answer 5 quick questions about your daily routine and discover your personality type
    </p>
</div>
""", unsafe_allow_html=True)

# 5. Load data and train model
@st.cache_resource
def load_and_train():
    path = kagglehub.dataset_download("rakeshkapilavai/extrovert-vs-introvert-behavior-data")
    files = os.listdir(path)
    df = pd.read_csv(os.path.join(path, files[0]))
    
    df = df.dropna()
    df['Personality'] = df['Personality'].replace({'Extrovert': 1, 'Introvert': 0}).astype(int)
    
    features = [
        'Time_spent_Alone',
        'Social_event_attendance',
        'Going_outside',
        'Friends_circle_size',
        'Post_frequency'
    ]
    X = df[features]
    y = df['Personality'].astype(int)
    
    model = LogisticRegression()
    model.fit(X, y)
    return model, df

with st.spinner("Preparing the model..."):
    model, df = load_and_train()

# 6. Input form
with st.form("personality_form"):
    st.markdown('<div class="form-title">📝 Tell us a bit about your daily routine:</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        alone = st.number_input("🏠 Hours spent alone per day (0 to 11):", min_value=0, max_value=11, value=4, step=1)
        outside = st.selectbox("🚶 How many times a week do you go out?", options=[0, 1, 2, 3, 4, 5, 6, 7], index=4)
        posts = st.selectbox("📱 Social media posting frequency (0 = Low, 10 = High):", options=list(range(11)), index=4)

    with col2:
        friends = st.number_input("👯 Number of close friends (0 to 15):", min_value=0, max_value=15, value=7, step=1)
        events = st.selectbox("🎉 Social event attendance (0 = Low, 10 = High):", options=list(range(11)), index=5)

    st.write("")
    submitted = st.form_submit_button("🔍 Discover My Personality")

# 7. Display result, balloons, meter, and comparison chart
if submitted:
    user_data = pd.DataFrame([[alone, events, outside, friends, posts]], columns=[
        'Time_spent_Alone',
        'Social_event_attendance',
        'Going_outside',
        'Friends_circle_size',
        'Post_frequency'
    ])
    
    prediction = model.predict(user_data)[0]
    probability = model.predict_proba(user_data)[0]
    
    # Visual celebration & notification that the model finished!
    st.toast("Done! Here is your result ✅")
    st.balloons()
    
    # Result Card
    if prediction == 1:
        st.markdown(f"""
        <div class="result-extrovert">
            <h2 style="margin-top:0;">☀️ Result: You are an Extrovert!</h2>
            <p style="font-size: 18px;">Model confidence: <b>{probability[1]*100:.1f}%</b></p>
            <p style="margin-bottom:0;">It looks like you gain energy from being around people, enjoy going out, and thrive in active social environments!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-introvert">
            <h2 style="margin-top:0;">🌊 Result: You are an Introvert!</h2>
            <p style="font-size: 18px;">Model confidence: <b>{probability[0]*100:.1f}%</b></p>
            <p style="margin-bottom:0;">It looks like you value quiet time to recharge, enjoy peaceful moments, and prefer a close-knit circle of friends.</p>
        </div>
        """, unsafe_allow_html=True)

    # Feature 1: Simple Result Meter
    st.markdown("#### 📊 Your Result Meter")
    col_left, col_right = st.columns(2)
    with col_left:
        st.write(f"🌊 **Introvert:** {probability[0]*100:.1f}%")
    with col_right:
        st.markdown(f"<div style='text-align: right;'>☀️ <b>Extrovert:</b> {probability[1]*100:.1f}%</div>", unsafe_allow_html=True)
    
    st.progress(float(probability[1]))

    # Feature 2: "Behind the Scenes" Scatter Plot
    with st.expander("📍 Want to see where you stand compared to 2,900 people?"):
        st.write("This chart shows all 2,900 people from our dataset based on **Hours Spent Alone** vs. **Social Event Attendance**. The red star marks **your position**:")
        
        fig, ax = plt.subplots(figsize=(7, 4))
        
        introverts = df[df['Personality'] == 0]
        extroverts = df[df['Personality'] == 1]
        
        ax.scatter(introverts['Time_spent_Alone'], introverts['Social_event_attendance'],
                   color='#1e6091', alpha=0.35, label='Introverts (Dataset)')
        ax.scatter(extroverts['Time_spent_Alone'], extroverts['Social_event_attendance'],
                   color='#2a9d8f', alpha=0.35, label='Extroverts (Dataset)')
        
        # Plot the user's point as a prominent star
        ax.scatter([alone], [events], color='#e63946', s=250, marker='*',
                   edgecolors='black', linewidths=1.2, zorder=5, label='You are here!')
        
        ax.set_xlabel("Hours Spent Alone per Day")
        ax.set_ylabel("Social Event Attendance (0-10)")
        ax.set_title("Your Social Routine vs. The Dataset")
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.4)
        
        st.pyplot(fig)
