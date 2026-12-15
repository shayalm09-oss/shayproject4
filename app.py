import os
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# 1. הגדרות עמוד
st.set_page_config(page_title="מוחצן או מופנם?", page_icon="🧠", layout="centered")

# 2. עיצוב מותאם אישית (יישור לימין + כרטיסיות יפות)
st.markdown("""
<style>
    .stApp {
        direction: rtl;
        text-align: right;
    }
    .header-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }
    .result-extrovert {
        background-color: #e6f4ea;
        border-right: 6px solid #34a853;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
    }
    .result-introvert {
        background-color: #e8f0fe;
        border-right: 6px solid #4285f4;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# 3. כותרת מעוצבת בראש האתר
st.markdown("""
<div class="header-box">
    <h1>🧠 מבחן האישיות: מוחצן או מופנם?</h1>
    <p style="font-size: 18px; margin-bottom: 0;">הזינו את ההרגלים היומיומיים שלכם, והמודל שלמד מ-2,900 אנשים יחזה את סוג האישיות שלכם!</p>
</div>
""", unsafe_allow_html=True)

# 4. טעינת הדאטה ואימון המודל (עם התיקון לשגיאה!)
@st.cache_resource
def load_and_train():
    path = kagglehub.dataset_download("rakeshkapilavai/extrovert-vs-introvert-behavior-data")
    files = os.listdir(path)
    df = pd.read_csv(os.path.join(path, files[0]))
    
    df = df.dropna()
    # התיקון: המרה מפורשת למספרים שלמים (int)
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

with st.spinner("מכין את המודל עבורכם..."):
    model = load_and_train()

# 5. שאלון אינטראקטיבי מסודר בשתי עמודות
st.subheader("📝 ספרו לנו קצת על השגרה שלכם:")

col1, col2 = st.columns(2)

with col1:
    alone = st.slider("🏠 שעות ביום לבד:", 0, 11, 4)
    events = st.slider("🎉 השתתפות באירועים (0-10):", 0, 10, 5)
    outside = st.slider("🚶 יציאות לבילוי בשבוע (0-7):", 0, 7, 4)

with col2:
    friends = st.slider("👯 מספר חברים קרובים (0-15):", 0, 15, 7)
    posts = st.slider("📱 תדירות פוסטים ברשתות (0-10):", 0, 10, 4)

st.write("") # רווח קטן

# 6. כפתור חיזוי מעוצב ותוצאה
if st.button("✨ גלו מה האישיות שלי! ✨", use_container_width=True):
    user_data = pd.DataFrame([[alone, events, outside, friends, posts]], columns=[
        'Time_spent_Alone',
        'Social_event_attendance',
        'Going_outside',
        'Friends_circle_size',
        'Post_frequency'
    ])
    
    prediction = model.predict(user_data)[0]
    probability = model.predict_proba(user_data)[0]
    
    st.balloons() # אפקט חגיגי!
    
    if prediction == 1:
        st.markdown(f"""
        <div class="result-extrovert">
            <h2>🎉 התוצאה: אתם מוחצנים (Extrovert)!</h2>
            <p style="font-size: 18px;">רמת ביטחון של המודל: <b>{probability[1]*100:.1f}%</b></p>
            <p>נראה שאתם מקבלים אנרגיה מחברה, אוהבים לצאת, לפגוש אנשים ולהיות במרכז העניינים!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-introvert">
            <h2>📚 התוצאה: אתם מופנמים (Introvert)!</h2>
            <p style="font-size: 18px;">רמת ביטחון של המודל: <b>{probability[0]*100:.1f}%</b></p>
            <p>נראה שאתם מעריכים זמן שקט עם עצמכם, נטענים ברגעים רגועים ומעדיפים מעגל חברים מצומצם ואיכותי.</p>
        </div>
        """, unsafe_allow_html=True)
