# Visual Question Answering with ViLT

## Description

This project is a **Visual Question Answering (VQA)** application that allows users to analyze images and automatically answer questions about their content.

The application is powered by **ViLT (Vision-and-Language Transformer)**, a state-of-the-art model for multimodal understanding (image + text). It processes both image patches and text tokens jointly, enabling strong performance on tasks such as Visual Question Answering.

## Features

* Upload images in **PNG, JPG, JPEG** formats
* Ask questions about the visual content of the image
* Generate answers using a pretrained ViLT model
* Simple and interactive interface built with Streamlit

## Tech Stack

* Streamlit – interactive user interface
* Transformers (Hugging Face) – model loading and inference
* Pillow (PIL) – image processing

## Example

**Input Image:**
(A dog playing with a ball in a park)

**Question:**
What animal is in the image?

**Answer:**
dog

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the application:

```bash
streamlit run app.py
```

3. Open your browser and interact with the app.

## License

This project is licensed under the MIT License.

