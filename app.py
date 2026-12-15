import os
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# 1. הגדרות עמוד ויישור לימין
st.set_page_config(page_title="מוחצן או מופנם?", page_icon="🧠")
st.markdown("<div dir='rtl'>", unsafe_allow_html=True)

st.title("🧠 בדיקת אישיות: מוחצן או מופנם?")
st.write("אפליקציה המבוססת על פרויקט למידת מכונה לסיווג אישיות לפי הרגלים חברתיים.")

# 2. טעינת הדאטה ואימון המודל (נשמר בזיכרון כדי שהאתר יהיה מהיר)
@st.cache_resource
def load_and_train():
    # הורדת הדאטה-סט מ-Kaggle
    path = kagglehub.dataset_download("rakeshkapilavai/extrovert-vs-introvert-behavior-data")
    files = os.listdir(path)
    df = pd.read_csv(os.path.join(path, files[0]))
    
    # ניקוי והמרת עמודת המטרה ל-0 ו-1
    df = df.dropna()
    df['Personality'] = df['Personality'].replace({'Extrovert': 1, 'Introvert': 0})
    
    # בחירת 5 המאפיינים
    features = [
        'Time_spent_Alone',
        'Social_event_attendance',
        'Going_outside',
        'Friends_circle_size',
        'Post_frequency'
    ]
    X = df[features]
    y = df['Personality']
    
    # אימון המודל
    model = LogisticRegression()
    model.fit(X, y)
    return model

# טעינת המודל
with st.spinner("טוען את המודל..."):
    model = load_and_train()

st.divider()
st.subheader("📝 ענו על 5 השאלות הבאות:")

# 3. קלט מהמשתמש בעזרת סליידרים פשוטים
alone = st.slider("כמה שעות ביום אתם מבלים לבד?", 0, 11, 4)
events = st.slider("עד כמה אתם משתתפים באירועים חברתיים? (0 = בכלל לא, 10 = המון)", 0, 10, 5)
outside = st.slider("כמה פעמים בשבוע אתם יוצאים מהבית לבילוי? (0 עד 7)", 0, 7, 4)
friends = st.slider("כמה חברים קרובים יש לכם? (0 עד 15)", 0, 15, 7)
posts = st.slider("באיזו תדירות אתם מעלים פוסטים לרשתות החברתיות? (0 עד 10)", 0, 10, 4)

# 4. כפתור חיזוי והצגת התוצאה
if st.button("גלו מה האישיות שלי! ✨"):
    # סידור הנתונים שהמשתמש הזין בטבלה קטנה
    user_data = pd.DataFrame([[alone, events, outside, friends, posts]], columns=[
        'Time_spent_Alone',
        'Social_event_attendance',
        'Going_outside',
        'Friends_circle_size',
        'Post_frequency'
    ])
    
    # קבלת התחזית וההסתברות
    prediction = model.predict(user_data)[0]
    probability = model.predict_proba(user_data)[0]
    
    st.divider()
    if prediction == 1:
        st.success(f"🎉 התוצאה: אתם **מוחצנים (Extrovert)**! (ביטחון של {probability[1]*100:.1f}%)")
        st.write("נראה שאתם מקבלים אנרגיה מחברה, אוהבים לצאת ולבלות עם אנשים!")
    else:
        st.info(f"📚 התוצאה: אתם **מופנמים (Introvert)**! (ביטחון של {probability[0]*100:.1f}%)")
        st.write("נראה שאתם מעריכים זמן שקט עם עצמכם ומעדיפים מעגל חברים מצומצם ואיכותי.")

st.markdown("</div>", unsafe_allow_html=True)
