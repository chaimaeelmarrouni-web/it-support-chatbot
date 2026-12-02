from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="CareDesk | Hospital IT Support",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
HISTORY_PATH = BASE_DIR / "historique.csv"
REQUIRED_COLUMNS = ["description", "category", "urgency", "solution"]


# ============================================================
# DESIGN SYSTEM
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #142b3b;
        --muted: #718493;
        --teal: #12a895;
        --teal-dark: #087f76;
        --line: #e5edf0;
        --surface: #ffffff;
        --canvas: #f4f8fa;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background: radial-gradient(circle at 88% 2%, rgba(18,168,149,.08), transparent 24rem), #f4f8fa;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem; }

    section[data-testid="stSidebar"] {
        background: #102c3b;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    section[data-testid="stSidebar"] * { color: #eaf4f5 !important; }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        background: rgba(255,255,255,.07) !important;
        border: 1px solid rgba(255,255,255,.13) !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #fff !important; }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #c4d5da !important; }
    section[data-testid="stSidebar"] [data-testid="stMetricDelta"] { color: #9de4c8 !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.13); }

    .brand-row { display:flex; align-items:center; gap:12px; padding:4px 0 20px; }
    .brand-mark {
        width:44px; height:44px; border-radius:14px; display:flex;
        align-items:center; justify-content:center; color:white;
        font-size:23px; font-weight:800;
        background:linear-gradient(145deg,#21c5ae,#087f76);
        box-shadow:0 8px 22px rgba(18,168,149,.25);
    }
    .brand-name { font:800 18px 'Manrope',sans-serif; letter-spacing:-.5px; color:#fff; }
    .brand-sub { color:#9bb4bd; font-size:11px; letter-spacing:1.5px; text-transform:uppercase; margin-top:2px; }

    .hero {
        position:relative; overflow:hidden; padding:30px 34px; border-radius:24px;
        color:white; background:linear-gradient(112deg,#102f40 0%,#164b58 58%,#087f76 100%);
        box-shadow:0 16px 38px rgba(16,47,64,.13); margin-bottom:24px;
    }
    .hero:after {
        content:""; position:absolute; width:270px; height:270px;
        border:1px solid rgba(255,255,255,.12); border-radius:50%;
        right:7%; top:-145px;
        box-shadow:0 0 0 32px rgba(255,255,255,.035),0 0 0 66px rgba(255,255,255,.025);
    }
    .hero-kicker { color:#a9e9df; text-transform:uppercase; letter-spacing:2px; font-size:10px; font-weight:800; margin-bottom:10px; }
    .hero h1 { color:white; font:800 clamp(26px,3vw,38px) 'Manrope',sans-serif; letter-spacing:-1.2px; margin:0 0 8px; }
    .hero p { color:#d3e6e9; margin:0; font-size:14px; max-width:650px; }
    .hero-chip {
        display:inline-flex; align-items:center; gap:7px; margin-top:19px;
        background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.16);
        border-radius:30px; padding:7px 12px; font-size:11px; color:#f2fffd;
    }
    .hero-dot { width:7px; height:7px; border-radius:50%; background:#60e3bd; display:inline-block; }

    .section-eyebrow { color:#0b9486; font-size:10px; font-weight:800; letter-spacing:1.7px; text-transform:uppercase; margin-bottom:5px; }
    .section-title { font:800 22px 'Manrope',sans-serif; color:#173344; letter-spacing:-.6px; margin:0 0 5px; }
    .section-help { color:#7a8d99; font-size:13px; margin-bottom:17px; }

    div[data-testid="stMetric"] {
        background:white; border:1px solid #e7eef1; border-radius:17px;
        padding:16px 18px; box-shadow:0 5px 18px rgba(20,43,59,.035);
    }
    div[data-testid="stMetricLabel"] { color:#748894; font-size:12px; font-weight:600; }
    div[data-testid="stMetricValue"] { color:#173344; font:800 27px 'Manrope',sans-serif; }
    div[data-testid="stMetricDelta"] { font-size:11px; }

    .panel {
        background:#fff; border:1px solid #e5edf0; border-radius:20px;
        padding:22px 24px; box-shadow:0 7px 22px rgba(20,43,59,.035); margin-bottom:16px;
    }
    .panel-label { color:#81939e; font-size:10px; text-transform:uppercase; letter-spacing:1.5px; font-weight:800; margin-bottom:8px; }
    .result-heading { display:flex; align-items:center; gap:10px; font:800 17px 'Manrope',sans-serif; color:#173344; margin-bottom:14px; }
    .result-icon {
        width:34px; height:34px; border-radius:11px; display:flex;
        align-items:center; justify-content:center; background:#e8f7f4; color:#078c7e; font-size:17px;
    }
    .solution-box {
        background:linear-gradient(120deg,#effaf7,#f7fbfc); border:1px solid #d9f0e9;
        border-left:4px solid #12a895; border-radius:14px; padding:18px 20px;
        color:#183746 !important; line-height:1.65; font-size:14px;
    }
    .solution-box, .solution-box * { color:#183746 !important; opacity:1 !important; }
    .confidence-track { height:7px; border-radius:20px; background:#e8eff1; overflow:hidden; margin-top:9px; }
    .confidence-fill { height:100%; border-radius:20px; background:linear-gradient(90deg,#14a995,#69d5b7); }
    .small-muted { color:#7b8f9a; font-size:11px; }
    .empty-state { background:white; border:1px dashed #cbdadd; border-radius:18px; text-align:center; padding:36px 20px; color:#78909b; }
    .empty-icon { font-size:32px; margin-bottom:8px; }
    .empty-title { color:#254354; font:800 16px 'Manrope',sans-serif; margin-bottom:5px; }

    div.stButton > button { border-radius:12px; border:1px solid #dce8e9; font-weight:700; min-height:43px; transition:all .18s ease; }
    div.stButton > button[kind="primary"] {
        color:white; border:0; background:linear-gradient(105deg,#13ad9b,#087f76);
        box-shadow:0 7px 16px rgba(18,168,149,.19);
    }
    div.stButton > button[kind="primary"]:hover { background:linear-gradient(105deg,#0d9d8d,#066f68); transform:translateY(-1px); }
    div[data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #e1eaed; }
    button[data-baseweb="tab"] { border-radius:10px 10px 0 0; padding:12px 17px; color:#718692; font-weight:700; }
    button[data-baseweb="tab"][aria-selected="true"] { color:#078c7e; border-bottom:3px solid #12a895; }
    .stTextArea textarea { border:1px solid #dce7e9; border-radius:13px; background:#fbfdfd; line-height:1.55; color:#183746 !important; }
    .stTextArea textarea:focus { border-color:#12a895; box-shadow:0 0 0 2px rgba(18,168,149,.10); }
    div[data-testid="stDataFrame"] { border:1px solid #e4ecef; border-radius:14px; overflow:hidden; }
    .footer { border-top:1px solid #e4ecef; margin-top:34px; padding-top:16px; display:flex; justify-content:space-between; color:#91a0a8; font-size:11px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA + MODEL
# ============================================================
@st.cache_data(show_spinner=False)
def load_dataset(path: str, modified_time: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(missing))

    data = data[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        data[column] = data[column].fillna("").astype(str).str.strip()

    data = data[
        (data["description"] != "")
        & (data["category"] != "")
        & (data["urgency"] != "")
        & (data["solution"] != "")
    ].reset_index(drop=True)

    if len(data) < 4:
        raise ValueError("La base doit contenir au moins 4 incidents complets.")
    if data["category"].nunique() < 2 or data["urgency"].nunique() < 2:
        raise ValueError("Il faut au moins deux catégories et deux niveaux d'urgence.")
    return data


@st.cache_resource(show_spinner="Préparation du moteur intelligent…")
def train_models(descriptions_tuple, categories_tuple, urgencies_tuple):
    descriptions = pd.Series(descriptions_tuple, dtype=str)
    categories = pd.Series(categories_tuple, dtype=str)
    urgencies = pd.Series(urgencies_tuple, dtype=str)

    vectorizer = TfidfVectorizer(ngram_range=(1, 3), min_df=1, max_df=0.95, sublinear_tf=True)
    X = vectorizer.fit_transform(descriptions)

    cat_classes = np.unique(categories)
    cat_weights = compute_class_weight("balanced", classes=cat_classes, y=categories)
    category_model = LogisticRegression(
        class_weight=dict(zip(cat_classes, cat_weights)), max_iter=1500, random_state=42
    ).fit(X, categories)

    urg_classes = np.unique(urgencies)
    urg_weights = compute_class_weight("balanced", classes=urg_classes, y=urgencies)
    urgency_model = LogisticRegression(
        class_weight=dict(zip(urg_classes, urg_weights)), max_iter=1500, random_state=42
    ).fit(X, urgencies)

    return vectorizer, category_model, urgency_model


def load_history():
    empty_history = pd.DataFrame(columns=[
        "date", "description", "predicted_category", "predicted_urgency",
        "confidence", "solution", "source"
    ])
    if not HISTORY_PATH.exists():
        return empty_history
    try:
        return pd.read_csv(HISTORY_PATH)
    except Exception:
        return empty_history


def save_history(description, category, urgency, confidence, solution, source):
    history = load_history()
    new_row = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": description,
        "predicted_category": category,
        "predicted_urgency": urgency,
        "confidence": round(float(confidence), 2),
        "solution": solution,
        "source": source,
    }])
    pd.concat([new_row, history], ignore_index=True).to_csv(HISTORY_PATH, index=False)


def urgency_style(value):
    normalized = str(value).strip().lower()
    if normalized in ("critique", "critical"):
        return "#fff0ef", "#c83d35", "Critique"
    if normalized in ("élevé", "eleve", "high"):
        return "#fff4e8", "#c87920", "Élevé"
    if normalized in ("moyen", "medium"):
        return "#fff8df", "#9a761c", "Moyen"
    return "#eaf8f1", "#23845d", "Faible"


# ============================================================
# LOAD DATA AND TRAIN MODELS
# ============================================================
try:
    if not DATA_PATH.exists():
        st.error("Le fichier data.csv est introuvable. Placez-le dans le même dossier que app.py.")
        st.stop()

    df = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    vectorizer, category_model, urgency_model = train_models(
        tuple(df["description"]), tuple(df["category"]), tuple(df["urgency"])
    )
except Exception as error:
    st.error("Impossible de préparer l'application.")
    st.exception(error)
    st.stop()


# ============================================================
# CALLBACK — MUST BE DEFINED BEFORE THE WIDGET
# ============================================================
def load_example():
    """Remplit le champ avant la reconstruction du widget Streamlit."""
    st.session_state["incident_description"] = (
        "L'imprimante ne répond plus et aucun document ne s'imprime."
    )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">✚</div>
            <div>
                <div class="brand-name">CareDesk</div>
                <div class="brand-sub">Hospital IT Support</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("CENTRE DE CONTRÔLE")
    st.metric("Incidents référencés", f"{len(df):,}")
    st.metric("Catégories", df["category"].nunique())
    st.metric("Niveaux de priorité", df["urgency"].nunique())
    st.markdown("---")
    st.caption("MOTEUR D'ANALYSE")
    st.markdown("**TF-IDF**  \n<small>Représentation du texte</small>", unsafe_allow_html=True)
    st.markdown("**Logistic Regression**  \n<small>Catégorie & urgence</small>", unsafe_allow_html=True)
    st.markdown("**Cosine Similarity**  \n<small>Recherche de solution proche</small>", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Python · Streamlit · Scikit-learn")
    st.caption("Version 2.0 · Interface repensée")


# ============================================================
# HERO + TOP KPIs
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">✦ Smart hospital technology</div>
        <h1>IT Support, made simpler.</h1>
        <p>Un assistant intelligent pour comprendre les incidents informatiques,
        identifier leur priorité et orienter rapidement vers une solution.</p>
        <div class="hero-chip"><span class="hero-dot"></span> Système prêt à analyser</div>
    </div>
    """,
    unsafe_allow_html=True,
)

history_df = load_history()
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Base de connaissances", f"{len(df)}", "incidents")
with k2:
    st.metric("Catégories couvertes", f"{df['category'].nunique()}", "types de problèmes")
with k3:
    st.metric("Analyses effectuées", f"{len(history_df)}", "sur cet appareil")
with k4:
    st.metric("Méthodes IA", "03", "texte · classification · similarité")
st.write("")


# ============================================================
# NAVIGATION
# ============================================================
tab_assistant, tab_history, tab_dashboard = st.tabs(
    ["✦  Assistant intelligent", "◷  Historique", "▥  Vue analytique"]
)


# ============================================================
# TAB 1 — ASSISTANT
# ============================================================
with tab_assistant:
    st.markdown('<div class="section-eyebrow">01 / Diagnostic</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Quel problème rencontrez-vous ?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-help">Décrivez l’incident avec vos propres mots. Le moteur IA vous proposera une catégorie, une priorité et une piste de résolution.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.markdown('<div class="panel-label">DESCRIPTION DE L’INCIDENT</div>', unsafe_allow_html=True)
        user_input = st.text_area(
            "Description",
            placeholder="Ex. : L'imprimante du service des urgences est allumée, mais aucun document ne sort et un voyant rouge clignote…",
            height=155,
            label_visibility="collapsed",
            key="incident_description",
        )
        example_col, count_col = st.columns([1, 1])
        with example_col:
            st.button(
                "↳ Utiliser un exemple",
                use_container_width=True,
                on_click=load_example,
            )
        with count_col:
            st.markdown(
                f'<div style="text-align:right;padding-top:10px" class="small-muted">{len(user_input)} caractères</div>',
                unsafe_allow_html=True,
            )
        analyze = st.button("Lancer le diagnostic  →", type="primary", use_container_width=True)

    with right:
        st.markdown(
            """
            <div class="panel" style="height:100%;min-height:230px">
                <div class="panel-label">COMMENT ÇA FONCTIONNE</div>
                <div style="display:flex;gap:12px;margin:17px 0">
                    <div class="result-icon">⌕</div>
                    <div><b style="color:#203e4d">01 · Comprendre</b><div class="small-muted">Le texte est transformé en données numériques avec TF-IDF.</div></div>
                </div>
                <div style="display:flex;gap:12px;margin:17px 0">
                    <div class="result-icon">✳</div>
                    <div><b style="color:#203e4d">02 · Classifier</b><div class="small-muted">L’IA estime la catégorie et le niveau d’urgence.</div></div>
                </div>
                <div style="display:flex;gap:12px;margin:17px 0">
                    <div class="result-icon">✓</div>
                    <div><b style="color:#203e4d">03 · Orienter</b><div class="small-muted">Une solution proche est recherchée dans la base.</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze:
        if not user_input.strip():
            st.warning("Veuillez décrire le problème avant de lancer le diagnostic.")
        else:
            clean_input = user_input.strip().lower()
            exact_rows = df[df["description"].str.lower().str.strip() == clean_input]

            if not exact_rows.empty:
                row = exact_rows.iloc[0]
                predicted_category = str(row["category"])
                predicted_urgency = str(row["urgency"])
                predicted_solution = str(row["solution"])
                confidence = 100.0
                source_type = "Correspondance exacte dans la base"
            else:
                input_vector = vectorizer.transform([user_input])
                predicted_category = str(category_model.predict(input_vector)[0])
                predicted_urgency = str(urgency_model.predict(input_vector)[0])

                probabilities = category_model.predict_proba(input_vector)[0]
                predicted_index = list(category_model.classes_).index(predicted_category)
                confidence = float(probabilities[predicted_index] * 100)

                same_category = df[df["category"] == predicted_category].copy()
                if same_category.empty:
                    same_category = df.copy()

                category_vectors = vectorizer.transform(same_category["description"])
                similarities = cosine_similarity(input_vector, category_vectors)[0]
                best_index = int(similarities.argmax())
                predicted_solution = str(same_category.iloc[best_index]["solution"])
                source_type = "Prédiction IA + recherche par similarité"

            save_history(
                user_input, predicted_category, predicted_urgency,
                confidence, predicted_solution, source_type
            )

            bg, fg, urgency_label = urgency_style(predicted_urgency)
            st.write("")
            st.markdown('<div class="section-eyebrow">02 / Résultat</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Diagnostic terminé</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-help">Voici les informations détectées pour votre incident.</div>', unsafe_allow_html=True)

            r1, r2, r3 = st.columns([1, 1, 1.15])
            with r1:
                st.markdown('<div class="panel-label">CATÉGORIE DÉTECTÉE</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div style="font:800 21px Manrope;color:#173344;margin:8px 0">{predicted_category}</div><div class="small-muted">Famille du problème</div>',
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown('<div class="panel-label">NIVEAU DE PRIORITÉ</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div style="display:inline-block;background:{bg};color:{fg};padding:7px 13px;border-radius:30px;font-weight:800;margin:7px 0">{urgency_label}</div><div class="small-muted">Urgence estimée</div>',
                    unsafe_allow_html=True,
                )
            with r3:
                st.markdown('<div class="panel-label">CONFIANCE DE CLASSIFICATION</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div style="font:800 21px Manrope;color:#173344;margin:8px 0">{confidence:.1f}%</div><div class="confidence-track"><div class="confidence-fill" style="width:{min(max(confidence, 0), 100)}%"></div></div><div class="small-muted" style="margin-top:7px">Probabilité associée à la catégorie prédite — ce n’est pas l’accuracy globale du modèle.</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="panel" style="margin-top:16px">
                    <div class="result-heading"><div class="result-icon">✦</div> Solution recommandée</div>
                    <div class="solution-box">{predicted_solution}</div>
                    <div class="small-muted" style="margin-top:12px">Origine du résultat : {source_type}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.success("Analyse enregistrée dans l’historique local.")


# ============================================================
# TAB 2 — HISTORY
# ============================================================
with tab_history:
    st.markdown('<div class="section-eyebrow">02 / Suivi</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Historique des diagnostics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-help">Retrouvez les analyses réalisées depuis cette installation de l’application.</div>',
        unsafe_allow_html=True,
    )

    history_df = load_history()
    if history_df.empty:
        st.markdown(
            '<div class="empty-state"><div class="empty-icon">◷</div><div class="empty-title">Aucune analyse pour le moment</div>Les diagnostics réalisés apparaîtront ici automatiquement.</div>',
            unsafe_allow_html=True,
        )
    else:
        h1, h2 = st.columns([1, 1])
        with h1:
            st.metric("Total des analyses", len(history_df))
        with h2:
            st.metric("Catégories rencontrées", history_df["predicted_category"].nunique())
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "confidence": st.column_config.NumberColumn("Confiance", format="%.1f%%"),
                "date": st.column_config.DatetimeColumn("Date", format="DD/MM/YYYY HH:mm") if "date" in history_df else "Date",
            },
        )
        download_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Télécharger l’historique CSV",
            data=download_data,
            file_name="historique_analyses.csv",
            mime="text/csv",
        )


# ============================================================
# TAB 3 — DASHBOARD
# ============================================================
with tab_dashboard:
    st.markdown('<div class="section-eyebrow">03 / Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Panorama des incidents</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-help">Une lecture rapide de la base de connaissances utilisée par l’assistant.</div>',
        unsafe_allow_html=True,
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown('<div class="panel-label">RÉPARTITION PAR CATÉGORIE</div>', unsafe_allow_html=True)
        category_counts = df["category"].value_counts().rename_axis("Catégorie")
        st.bar_chart(category_counts, color="#12a895", use_container_width=True)
    with chart_right:
        st.markdown('<div class="panel-label">RÉPARTITION PAR URGENCE</div>', unsafe_allow_html=True)
        urgency_counts = df["urgency"].value_counts().rename_axis("Priorité")
        st.bar_chart(urgency_counts, color="#367f91", use_container_width=True)

    st.markdown('<div class="panel-label" style="margin-top:18px">BASE DE CONNAISSANCES</div>', unsafe_allow_html=True)
    search = st.text_input(
        "Rechercher dans les incidents",
        placeholder="Rechercher une description, catégorie, urgence…",
    )
    filtered = df.copy()
    if search.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"{len(filtered)} incident(s) affiché(s) sur {len(df)}")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=360)


# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div class="footer">
        <span>CareDesk · Hospital IT Support</span>
        <span>Built with Python & Machine Learning</span>
    </div>
    """,
    unsafe_allow_html=True,
)
