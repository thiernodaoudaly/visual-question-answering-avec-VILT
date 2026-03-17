# Visual Question Answering with ViLT

## Overview

Visual Question Answering (VQA) is a multimodal AI task that requires understanding both visual and textual information.

Given an image and a question, the model must produce a correct answer.

## ViLT Architecture

ViLT (Vision-and-Language Transformer) is a transformer-based model designed for efficient multimodal learning.

Unlike previous approaches, ViLT processes images as sequences of patches directly inside the transformer.

This avoids the need for heavy convolutional visual encoders.

## Input Representation

Two modalities are combined:

- Image patches
- Text tokens

These inputs are embedded and processed together inside a transformer.

## Training Objective

The model is trained to predict the correct answer from a set of candidate answers.

Loss: Cross-entropy classification.

## Advantages of ViLT

- Efficient multimodal learning
- Reduced computational cost
- Strong performance on VQA benchmarks