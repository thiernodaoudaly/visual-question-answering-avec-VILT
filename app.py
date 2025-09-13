import streamlit as st
from transformers import ViltProcessor, ViltForQuestionAnswering
from PIL import Image, UnidentifiedImageError

# Charger le modèle et le processeur ViLT
MODEL_NAME = "dandelin/vilt-b32-finetuned-vqa"
processor = ViltProcessor.from_pretrained(MODEL_NAME)
model = ViltForQuestionAnswering.from_pretrained(MODEL_NAME)

# Fonction pour obtenir une réponse formatée
def get_vilt_response(image, question):
    encoding = processor(image, question, return_tensors="pt")
    outputs = model(**encoding)
    logits = outputs.logits
    idx = logits.argmax(-1).item()
    answer = model.config.id2label[idx]
    return answer

# Application principale
st.markdown(
    """
    <style>
    .title {
        text-align: center;
        font-size: 3em;
        font-weight: bold;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("<div class='title'>Tontu ma</div>", unsafe_allow_html=True)

st.markdown("""
    <div style='padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
    <h4>Plateforme d'analyse d'images intelligente</h4>
    <p>Posez des questions sur vos images et obtenez des réponses instantanées grâce au modèle ViLT !</p>
    </div>
""", unsafe_allow_html=True)

# Chargement de l'image et saisie de la question
uploaded_image = st.file_uploader("Téléchargez une image :", type=["png", "jpg", "jpeg"])
question = st.text_input("Posez une question sur l'image :")

# Traitement de l'image et de la question si elles sont fournies
if uploaded_image and question:
    try:
        # Charger l'image avec PIL
        image = Image.open(uploaded_image)
        st.image(image, caption="Image téléchargée", use_container_width=True)
        answer = get_vilt_response(image, question)
        # Affichage de la réponse
        st.write(f"Réponse: {answer}")
    except UnidentifiedImageError:
        st.error("Erreur : Le fichier téléchargé n'est pas une image valide. Veuillez essayer un autre fichier.")

