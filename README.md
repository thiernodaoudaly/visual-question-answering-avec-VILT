# Visual Question Answering (VQA) avec ViLT

## Description
Ce mini projet est une application de **Visual Question Answering (VQA)** qui permet d’analyser vos images et de répondre automatiquement à vos questions.  
L’application s’appuie sur le modèle **[ViLT (Vision-and-Language Transformer)](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa)**, un modèle de pointe pour la compréhension multimodale (image + texte).

## Fonctionnalités
- Téléversement d’images au format **PNG, JPG, JPEG**  
- Pose de questions sur le contenu visuel de l’image  
- Génération de réponses via le modèle ViLT pré-entraîné  
- Interface simple et intuitive grâce à **Streamlit**  

## Technologies utilisées
- [Streamlit](https://streamlit.io/) – pour l’interface utilisateur interactive  
- [Transformers (Hugging Face)](https://huggingface.co/transformers/) – pour charger et utiliser le modèle ViLT  
- [Pillow (PIL)](https://pillow.readthedocs.io/) – pour la manipulation d’images  

