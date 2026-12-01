
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics.pairwise import cosine_similarity

# CONFIGURATION DE L'APPLICATION
st.set_page_config(
    page_title="Assistant de Support Informatique",
    layout="wide",
    page_icon="🛠️",
    initial_sidebar_state="expanded"
)

# PERSONNALISATION DE L'INTERFACE UTILISATEUR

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

# ENTRAÎNEMENT ET MISE EN CACHE DES MODÈLES
@st.cache_resource
def train_model():

    # Chargement du jeu de données
    df = pd.read_csv("data.csv", encoding="utf-8-sig")

    # Définition des variables d'entrée et des variables cibles
    X = df["description"].astype(str)
    y_cat = df["category"]
    y_urg = df["urgency"]

    # Vectorisation des descriptions avec TF-IDF
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True
    )

    X_vec = vectorizer.fit_transform(X)

    # Calcul des poids des classes pour gérer le déséquilibre des données
    weights_cat = compute_class_weight(
        'balanced',
        classes=np.unique(y_cat),
        y=y_cat
    )

    class_weight_cat = dict(zip(np.unique(y_cat), weights_cat))

    weights_urg = compute_class_weight(
        'balanced',
        classes=np.unique(y_urg),
        y=y_urg
    )

    class_weight_urg = dict(zip(np.unique(y_urg), weights_urg))

    # Initialisation des modèles de classification
    clf_cat = LogisticRegression(
        class_weight=class_weight_cat,
        max_iter=1000,
        random_state=42
    )

    clf_urg = LogisticRegression(
        class_weight=class_weight_urg,
        max_iter=1000,
        random_state=42
    )

    # Entraînement des modèles
    clf_cat.fit(X_vec, y_cat)
    clf_urg.fit(X_vec, y_urg)

    # Création d'un dictionnaire associant chaque description à sa solution
    solutions_dict = dict(
        zip(
            df["description"].str.strip().str.lower(),
            df["solution"]
        )
    )

    return vectorizer, clf_cat, clf_urg, df, solutions_dict


# Chargement des modèles entraînés
vectorizer, clf_cat, clf_urg, df, solutions_dict = train_model()


# EN-TÊTE DE L'APPLICATION
st.markdown(
    '<p class="main-header">🛠️ Assistant de Support Informatique</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-header">Assistant intelligent pour la résolution des problèmes informatiques, des imprimantes et des réseaux à l’hôpital Saniat Rmel</p>',
    unsafe_allow_html=True
)


# SAISIE ET RECHERCHE DU PROBLÈME

col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_input(
        "✍️ Décrivez votre problème :",
        placeholder="Exemple : ordinateur bloqué (freeze) ou imprimante qui ne fonctionne pas",
        help="Décrivez votre problème en arabe ou en français."
    )

with col2:
    st.write("")
    st.write("")

    search_btn = st.button(
        "🔍 Résoudre le problème",
        use_container_width=True,
        type="primary"
    )


# TRAITEMENT ET PRÉDICTION
if search_btn and user_input:

    user_clean = user_input.strip().lower()

    # Recherche d'une correspondance exacte dans la base de données
    if user_clean in solutions_dict:

        row = df[
            df["description"].str.strip().str.lower() == user_clean
        ].iloc[0]

        pred_sol = row["solution"]
        pred_cat = row["category"]
        pred_urg = row["urgency"]

        confidence = 100.0
        exact_match = True

    else:

        # Transformation du problème saisi en représentation TF-IDF
        input_vec = vectorizer.transform([user_input])

        # Prédiction de la catégorie et du niveau d'urgence
        pred_cat = clf_cat.predict(input_vec)[0]
        pred_urg = clf_urg.predict(input_vec)[0]

        # Filtrage des problèmes appartenant à la catégorie prédite
        df_same_cat = df[df['category'] == pred_cat]

        X_same_cat = vectorizer.transform(
            df_same_cat["description"]
        )

        # Calcul de la similarité cosinus entre les descriptions
        sims = cosine_similarity(
            input_vec,
            X_same_cat
        )[0]

        # Sélection du problème le plus similaire
        best_idx = sims.argmax()

        pred_sol = df_same_cat.iloc[best_idx]['solution']

        # Calcul du niveau de confiance de la prédiction
        probs = clf_cat.predict_proba(input_vec)[0]

        classes = clf_cat.classes_

        cat_idx = list(classes).index(pred_cat)

        confidence = probs[cat_idx] * 100

        exact_match = False


    # AFFICHAGE DES RÉSULTATS

    col1, col2, col3 = st.columns(3)

    # Affichage de la catégorie prédite
    with col1:

        st.markdown(f"""
        <div class="result-card">
            <h4>📂 Catégorie</h4>
            <h2>{pred_cat}</h2>
        </div>
        """, unsafe_allow_html=True)


    # Affichage du niveau d'urgence
    with col2:

        color = (
            "#EF4444" if pred_urg == "critique"
            else "#F59E0B" if pred_urg == "moyen"
            else "#10B981"
        )

        st.markdown(f"""
        <div class="result-card" style="background: linear-gradient(135deg, {color} 0%, {color}dd 100%);">
            <h4>⚡ Niveau d'urgence</h4>
            <h2>{pred_urg.upper()}</h2>
        </div>
        """, unsafe_allow_html=True)


    # Affichage du score de confiance
    with col3:

        st.markdown(f"""
        <div class="result-card" style="background: linear-gradient(135deg, #10B981 0%, #059669 100%);">
            <h4>📊 Score de confiance</h4>
            <h2>{confidence:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)


    # Indication du type de correspondance obtenu
    if exact_match:

        st.success(
            "✅ Le problème a été retrouvé exactement dans la base de données."
        )

    else:

        st.info(
            "💡 La solution proposée correspond au problème le plus similaire identifié."
        )


    # Affichage de la solution recommandée
    st.markdown("### 🔧 Solution recommandée")

    st.markdown(
        f'<div class="solution-box">{pred_sol}</div>',
        unsafe_allow_html=True
    )


# BARRE LATÉRALE : TABLEAU DE BORD

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3652/3652191.png",
        width=100
    )

    st.title("Tableau de bord")

    # Affichage des statistiques de la base de données
    st.metric("📊 Nombre de problèmes", len(df))

    st.metric(
        "📂 Nombre de catégories",
        len(df['category'].unique())
    )

    st.divider()


    # ÉVALUATION DES PERFORMANCES DU MODÈLE
    
    if st.button(
        "📈 Évaluer la précision du modèle",
        use_container_width=True
    ):

        X_test = vectorizer.transform(df["description"])

        y_pred = clf_cat.predict(X_test)

        acc = accuracy_score(df["category"], y_pred)

        st.success(f"Précision = {acc*100:.2f}%")

        with st.expander("Rapport d'évaluation détaillé"):

            st.text(
                classification_report(
                    df["category"],
                    y_pred,
                    zero_division=0
                )
            )


    st.divider()

    # Conseils et informations sur l'application
    st.caption(
        "💡 Conseil : décrivez votre problème avec précision pour obtenir une prédiction plus pertinente."
    )

    st.caption(
        "🚀 Développé avec Streamlit et Scikit-learn"
    )
