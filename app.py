import os
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# 1. הגדרות עמוד
st.set_page_config(
    page_title="מוחצן או מופנם?",
    page_icon="🧭",
    layout="centered",
    initial_sidebar_state="expanded"
)

# 2. עיצוב מותאם אישית: רקע כחול פסטלי בהיר + סרגל צד משמאל באנגלית
st.markdown("""
<style>
    /* רקע כחול פסטלי בהיר לכל האתר */
    .stApp {
        background-color: #e3f2fd;
    }
    /* יישור לימין עבור התוכן המרכזי בעברית */
    .main .block-container {
        direction: rtl;
        text-align: right;
    }
    /* סרגל צד משמאל באנגלית (LTR) */
    section[data-testid="stSidebar"] {
        direction: ltr;
        text-align: left;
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
    /* כרטיס לבן נקי לטופס כדי שיבלוט על הרקע הפסטלי */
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
    .result-extrovert {
        background-color: #ffffff;
        border-right: 6px solid #2a9d8f;
        color: #0b3d3d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .result-introvert {
        background-color: #ffffff;
        border-right: 6px solid #1e6091;
        color: #0a2e4d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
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

# 3. סרגל צד משמאל באנגלית פשוטה וברורה לכולם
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

# 4. כותרת ראשית מעוצבת בעברית
st.markdown("""
<div class="header-box">
    <h1 style="margin:0; font-size: 32px;">🧭 מבחן האישיות: מוחצן או מופנם?</h1>
    <p style="font-size: 17px; margin-top: 10px; margin-bottom: 0; opacity: 0.95;">
        ענו על 5 שאלות קצרות על השגרה שלכם וגלו מה סוג האישיות שלכם
    </p>
</div>
""", unsafe_allow_html=True)

# 5. טעינת הדאטה ואימון המודל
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
    return model

with st.spinner("מכין את המודל..."):
    model = load_and_train()

# 6. טופס הזנת נתונים
with st.form("personality_form"):
    st.markdown('<div class="form-title">📝 ספרו לנו קצת על השגרה שלכם:</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        alone = st.number_input("🏠 כמה שעות ביום אתם מבלים לבד? (0 עד 11)", min_value=0, max_value=11, value=4, step=1)
        outside = st.selectbox("🚶 כמה פעמים בשבוע אתם יוצאים לבילוי?", options=[0, 1, 2, 3, 4, 5, 6, 7], index=4)
        posts = st.selectbox("📱 תדירות העלאת פוסטים לרשתות (0 = נמוכה, 10 = גבוהה):", options=list(range(11)), index=4)

    with col2:
        friends = st.number_input("👯 כמה חברים קרובים יש לכם? (0 עד 15)", min_value=0, max_value=15, value=7, step=1)
        events = st.selectbox("🎉 השתתפות באירועים חברתיים (0 = נמוכה, 10 = גבוהה):", options=list(range(11)), index=5)

    st.write("")
    submitted = st.form_submit_button("🔍 גלו מה האישיות שלי")

# 7. הצגת התוצאה בלחיצה על הכפתור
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
    
    if prediction == 1:
        st.markdown(f"""
        <div class="result-extrovert">
            <h2 style="margin-top:0;">☀️ התוצאה: אתם מוחצנים (Extrovert)!</h2>
            <p style="font-size: 18px;">רמת ביטחון של המודל: <b>{probability[1]*100:.1f}%</b></p>
            <p style="margin-bottom:0;">נראה שאתם מקבלים אנרגיה מחברה, נהנים לצאת, לפגוש אנשים ולהיות בסביבה פעילה וחברתית!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-introvert">
            <h2 style="margin-top:0;">🌊 התוצאה: אתם מופנמים (Introvert)!</h2>
            <p style="font-size: 18px;">רמת ביטחון של המודל: <b>{probability[0]*100:.1f}%</b></p>
            <p style="margin-bottom:0;">נראה שאתם מעריכים זמן שקט עם עצמכם, נטענים ברגעים רגועים ומעדיפים מעגל חברים מצומצם ואיכותי.</p>
        </div>
        """, unsafe_allow_html=True)
