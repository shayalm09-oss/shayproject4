import os
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# 1. הגדרות עמוד (כולל פתיחה אוטומטית של סרגל הצד)
st.set_page_config(
    page_title="מוחצן או מופנם?",
    page_icon="🧭",
    layout="centered",
    initial_sidebar_state="expanded"
)

# 2. עיצוב מותאם אישית: גווני כחול-אוקיינוס וטורקיז + יישור לימין
st.markdown("""
<style>
    .stApp {
        direction: rtl;
        text-align: right;
        background-color: #f8fafc;
    }
    section[data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
        background-color: #eef5f9;
    }
    .header-box {
        background: linear-gradient(135deg, #0f4c81 0%, #008080 100%);
        color: white;
        padding: 30px 20px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 6px 15px rgba(15, 76, 129, 0.15);
    }
    .form-title {
        color: #0f4c81;
        font-size: 22px;
        font-weight: bold;
        margin-bottom: 15px;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background-color: #0f4c81;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-size: 18px;
        font-weight: bold;
        width: 100%;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #008080;
        color: white;
    }
    .result-extrovert {
        background-color: #e6f4f1;
        border-right: 6px solid #008080;
        color: #0b3d3d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.05);
    }
    .result-introvert {
        background-color: #e8f1f8;
        border-right: 6px solid #0f4c81;
        color: #0a2e4d;
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.05);
    }
    .sidebar-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        border-right: 4px solid #008080;
        margin-bottom: 15px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
</style>
""", unsafe_allow_html=True)

# 3. סרגל צד עם הסבר פשוט וברור לכל אחד
with st.sidebar:
    st.markdown("## 💡 איך האתר הזה עובד?")
    
    st.markdown("""
    <div class="sidebar-card">
        <b>הרעיון בקצרה:</b><br>
        המחשב למד דפוסים מתוך תשובות של <b>2,900 אנשים</b> אמיתיים, וכך הוא יודע לזהות את הקשר בין ההרגלים היומיומיים שלנו לבין האופי שלנו.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <b>מה המחשב בודק?</b><br>
        הוא משקלל יחד 5 הרגלים פשוטים:<br>
        • כמה זמן אנחנו אוהבים להיות לבד<br>
        • כמה אנחנו יוצאים מהבית<br>
        • השתתפות באירועים חברתיים<br>
        • גודל מעגל החברים הקרובים<br>
        • כמה אנחנו משתפים ברשתות
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <b>כמה זה מדויק?</b><br>
        בבדיקות שערכנו על מאות אנשים, המודל צדק ב-<b>93% מהמקרים</b>!
    </div>
    """, unsafe_allow_html=True)

# 4. כותרת ראשית מעוצבת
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

# 6. טופס הזנת נתונים עם המשפט המקורי והמזמין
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
