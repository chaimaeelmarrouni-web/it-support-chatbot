import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

st.set_page_config(
    page_title="IT Support Assistant",
    layout="wide",
    page_icon="🛠️",
    initial_sidebar_state="expanded"
)

# CSS باش يبان نقي
st.markdown("""
<style>
   .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.5rem;
    }
   .sub-header {
        text-align: center;
        color: #6B7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
   .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
    }
   .solution-box {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #3B82F6;
        font-size: 1.05rem;
        line-height: 1.8;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model():
    df = pd.read_csv("data.csv", encoding="utf-8-sig")

    X = df["description"].astype(str)
    y_cat = df["category"]
    y_urg = df["urgency"]

    vectorizer = TfidfVectorizer(ngram_range=(1,3), min_df=1, max_df=0.9, sublinear_tf=True)
    X_vec = vectorizer.fit_transform(X)

    weights_cat = compute_class_weight('balanced', classes=np.unique(y_cat), y=y_cat)
    class_weight_cat = dict(zip(np.unique(y_cat), weights_cat))

    weights_urg = compute_class_weight('balanced', classes=np.unique(y_urg), y=y_urg)
    class_weight_urg = dict(zip(np.unique(y_urg), weights_urg))

    clf_cat = LogisticRegression(class_weight=class_weight_cat, max_iter=1000, random_state=42)
    clf_urg = LogisticRegression(class_weight=class_weight_urg, max_iter=1000, random_state=42)

    clf_cat.fit(X_vec, y_cat)
    clf_urg.fit(X_vec, y_urg)

    solutions_dict = dict(zip(df["description"].str.strip().str.lower(), df["solution"]))

    return vectorizer, clf_cat, clf_urg, df, solutions_dict

vectorizer, clf_cat, clf_urg, df, solutions_dict = train_model()

# الهيدر
st.markdown('<p class="main-header">🛠️ IT Support Assistant</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header"> مساعد ذكي لحل مشاكل الحاسوب والطابعات والشبكات لمستشفى سانية الرمل</p>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_input(
        "✍️ وصفي المشكل ديالك:",
        placeholder="مثال: ordinateur se bloque freeze أو الطابعة لا تطبع",
        help="كتبي المشكل بالعربية أو الفرنسية"
    )

with col2:
    st.write("")
    st.write("")
    search_btn = st.button("🔍 حل المشكل", use_container_width=True, type="primary")

if search_btn and user_input:
    user_clean = user_input.strip().lower()

    # بحث مباشر
    if user_clean in solutions_dict:
        row = df[df["description"].str.strip().str.lower() == user_clean].iloc[0]
        pred_sol = row["solution"]
        pred_cat = row["category"]
        pred_urg = row["urgency"]
        confidence = 100.0
        exact_match = True
    else:
        input_vec = vectorizer.transform([user_input])
        pred_cat = clf_cat.predict(input_vec)[0]
        pred_urg = clf_urg.predict(input_vec)[0]

        df_same_cat = df[df['category'] == pred_cat]
        X_same_cat = vectorizer.transform(df_same_cat["description"])
        sims = cosine_similarity(input_vec, X_same_cat)[0]
        best_idx = sims.argmax()
        pred_sol = df_same_cat.iloc[best_idx]['solution']

        probs = clf_cat.predict_proba(input_vec)[0]
        classes = clf_cat.classes_
        cat_idx = list(classes).index(pred_cat)
        confidence = probs[cat_idx] * 100
        exact_match = False

    # عرض النتائج فكارتات
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="result-card">
            <h4>📂 التصنيف</h4>
            <h2>{pred_cat}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        color = "#EF4444" if pred_urg == "critique" else "#F59E0B" if pred_urg == "moyen" else "#10B981"
        st.markdown(f"""
        <div class="result-card" style="background: linear-gradient(135deg, {color} 0%, {color}dd 100%);">
            <h4>⚡ الأولوية</h4>
            <h2>{pred_urg.upper()}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="result-card" style="background: linear-gradient(135deg, #10B981 0%, #059669 100%);">
            <h4>📊 الثقة</h4>
            <h2>{confidence:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    if exact_match:
        st.success("✅ تم العثور على المشكل بالضبط في قاعدة البيانات")
    else:
        st.info("💡 هذا أقرب حل للمشكل ديالك")

    st.markdown("### 🔧 الحل المقترح")
    st.markdown(f'<div class="solution-box">{pred_sol}</div>', unsafe_allow_html=True)

# السايدبار
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3652/3652191.png", width=100)
    st.title("لوحة التحكم")

    st.metric("📊 عدد المشاكل", len(df))
    st.metric("📂 التصنيفات", len(df['category'].unique()))

    st.divider()

    if st.button("📈 اختبار دقة الموديل", use_container_width=True):
        X_test = vectorizer.transform(df["description"])
        y_pred = clf_cat.predict(X_test)
        acc = accuracy_score(df["category"], y_pred)
        st.success(f"الدقة = {acc*100:.2f}%")
        with st.expander("تقرير مفصل"):
            st.text(classification_report(df["category"], y_pred, zero_division=0))

    st.divider()
    st.caption("💡 نصيحة: كتبي المشكل واضح باش الثقة تكون عالية")
    st.caption("🚀 صنع بـ Streamlit + Scikit-learn")