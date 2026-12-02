
import streamlit as st
import joblib
import json
import random
import re
from pathlib import Path


st.set_page_config(
    page_title="SmartISET Kébili | Assistant étudiant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* Page principale */
.stApp {
    background: linear-gradient(135deg, #f5f7ff 0%, #f0f5fa 100%);
    color: #243047;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142b4a 0%, #203d64 100%);
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.sidebar-logo {
    text-align: center;
    padding: 20px 8px;
}

.sidebar-logo .logo-icon {
    font-size: 48px;
}

.sidebar-logo h2 {
    color: white;
    font-size: 23px;
    margin: 8px 0 3px 0;
}

.sidebar-logo p {
    color: #cbd8ee;
    font-size: 13px;
}

.sidebar-info {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    padding: 15px;
    margin-top: 20px;
    line-height: 1.7;
}

/* Header */
.hero {
    background: linear-gradient(115deg, #17365d, #315b91, #6476bd);
    padding: 34px;
    border-radius: 23px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 30px rgba(31, 62, 105, 0.15);
}

.hero-label {
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 7px 13px;
    border-radius: 30px;
    display: inline-block;
    font-size: 12px;
    letter-spacing: 1px;
}

.hero h1 {
    color: white !important;
    font-size: 34px !important;
    margin: 17px 0 8px 0 !important;
    font-weight: 800;
}

.hero p {
    color: #e6edfa;
    font-size: 16px;
    margin-bottom: 0;
    line-height: 1.7;
}

/* Section titles */
.section-title {
    color: #203c62;
    font-size: 21px;
    font-weight: 750;
    margin: 25px 0 14px 0;
}

/* Feature cards */
.feature-card {
    background: white;
    border: 1px solid #e4eaf3;
    border-radius: 17px;
    padding: 19px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(30, 55, 90, 0.045);
}

.feature-card .emoji {
    font-size: 27px;
}

.feature-card h4 {
    color: #24466e;
    font-size: 15px;
    margin: 9px 0 5px 0;
}

.feature-card p {
    color: #738096;
    font-size: 12px;
    line-height: 1.5;
    margin: 0;
}

/* Status badge */
.status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: #18794e;
    background: #e7f7ef;
    border: 1px solid #c8edda;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 12px;
    font-weight: 700;
}

/* Chat area */
[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e7edf5;
    border-radius: 17px;
    padding: 14px 17px;
    box-shadow: 0 4px 14px rgba(30, 55, 90, 0.035);
    margin-bottom: 12px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 16px;
}

/* Buttons */
.stButton > button {
    border-radius: 12px;
    border: 1px solid #dce5f2;
    background: white;
    color: #24466e;
    font-weight: 600;
    min-height: 45px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #edf3ff;
    border-color: #8da9d3;
    color: #17365d;
}

/* Footer */
.footer {
    text-align: center;
    color: #8390a4;
    font-size: 12px;
    padding: 22px 5px 5px 5px;
    line-height: 1.8;
}

div[data-testid="stDivider"] {
    border-color: #e0e8f2;
}

</style>
""", unsafe_allow_html=True)

#CHARGEMENT DU MODELE ET DU DATASET# 

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "smartiset_model.joblib"
DATASET_PATH = BASE_DIR / "dataset" / "dataset_smartiset.json"


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


@st.cache_data
def charger_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as fichier:
        return json.load(fichier)


try:
    bundle = charger_modele()
    data = charger_dataset()

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]

except Exception as erreur:
    st.error(f"Erreur de chargement : {erreur}")
    st.info("Vérifiez les chemins du modèle et du dataset.")
    st.stop()


#foction de nettoyage dz la qst de uti#

def nettoyer_question(question):
    question = question.lower()
    question = re.sub(r"[^\w\s]", " ", question)
    question = re.sub(r"\s+", " ", question)
    return question.strip()

#def predire l'intention de qst#
def predire_intention(question):
    question_nettoyee = nettoyer_question(question)

    if not question_nettoyee:
        return None

    question_vectorisee = vectorizer.transform(
        [question_nettoyee]
    )

    return model.predict(question_vectorisee)[0]


def obtenir_reponse(intention_predite):
    for intention in data["intents"]:
        if intention["tag"] == intention_predite:
            return random.choice(intention["responses"])

    return random.choice(data["fallback"]["responses"])


def chatbot_reponse(question):
    intention = predire_intention(question)

    if intention is None:
        return "Veuillez écrire une question pour commencer."

    return obtenir_reponse(intention)



with st.sidebar:

    st.markdown("""
    <div class="sidebar-logo">
        <div class="logo-icon">🎓</div>
        <h2>SmartISET Kébili</h2>
        <p>Assistant Virtuel Intelligent</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ✨ Navigation")

    st.markdown("""
    <div class="sidebar-info">
        <b>💬 Assistant étudiant</b><br>
        Posez vos questions sur la vie universitaire
        et obtenez une réponse instantanée.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📚 Domaines disponibles")

    domaines = [
        "📝 Inscription",
        "📅 Examens et emploi du temps",
        "📊 Notes et absences",
        "💼 Stages",
        "🎁 Bourses universitaires",
        "🍽️ Foyer et restaurant",
        "☎️ Contact administratif"
    ]

    for domaine in domaines:
        st.markdown(f"- {domaine}")

    st.divider()

    st.markdown("""
    <div class="sidebar-info">
        <b>🤖 Technologie</b><br>
        NLP · TF-IDF · Linear SVM<br><br>
        <b>🏫 Établissement</b><br>
        ISET de Kébili
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔄 Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


st.markdown("""
<div class="hero">
    <span class="hero-label">🎓 VOTRE ASSISTANT UNIVERSITAIRE</span>
    <h1>Bienvenue sur SmartISET Kébili</h1>
    <p>
        Votre compagnon intelligent pour la vie universitaire.
        Posez vos questions, trouvez des informations et
        simplifiez votre parcours étudiant.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<span class="status">● Assistant disponible</span>',
    unsafe_allow_html=True
)


st.markdown(
    '<div class="section-title">✨ Que puis-je faire pour vous ?</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="emoji">📝</div>
        <h4>Vie académique</h4>
        <p>Inscriptions, examens, notes et absences.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="emoji">💼</div>
        <h4>Vie professionnelle</h4>
        <p>Stages et informations sur le parcours professionnel.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="emoji">🎁</div>
        <h4>Vie universitaire</h4>
        <p>Bourses, foyer, restaurant et administration.</p>
    </div>
    """, unsafe_allow_html=True)



if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! 👋 Bienvenue sur SmartISET Kébili. "
                "Je suis votre assistant virtuel. "
                "Comment puis-je vous aider aujourd'hui ?"
            )
        }
    ]



st.markdown(
    '<div class="section-title">💡 Questions fréquentes</div>',
    unsafe_allow_html=True
)

suggestions = [
    "Comment faire mon inscription ?",
    "Quand commencent les examens ?",
    "Comment consulter mes notes ?",
    "Comment obtenir une bourse ?"
]

col1, col2 = st.columns(2)

question_suggeree = None

with col1:
    if st.button("📝 Inscription", use_container_width=True):
        question_suggeree = suggestions[0]

    if st.button("📊 Consulter mes notes", use_container_width=True):
        question_suggeree = suggestions[2]

with col2:
    if st.button("📅 Dates des examens", use_container_width=True):
        question_suggeree = suggestions[1]

    if st.button("🎁 Demande de bourse", use_container_width=True):
        question_suggeree = suggestions[3]



st.markdown(
    '<div class="section-title">💬 Votre conversation</div>',
    unsafe_allow_html=True
)

chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


question = st.chat_input(
    "Écrivez votre question ici..."
)

if question_suggeree:
    question = question_suggeree

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    reponse = chatbot_reponse(question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reponse
    })

    st.rerun()

st.divider()

st.markdown("""
<div class="footer">
    <b>🎓 SmartISET Kébili</b><br>
    Assistant Virtuel Intelligent pour les Étudiants<br>
    Développé avec Python · Machine Learning · NLP · Streamlit<br><br>
    <span>
        Les informations administratives doivent être confirmées
        auprès de l'administration de l'ISET de Kébili.
    </span>
</div>
""", unsafe_allow_html=True)
