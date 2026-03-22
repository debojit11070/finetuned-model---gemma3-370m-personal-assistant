---
title: Gemma 3 270M — Base vs Fine-Tuned Personal Assistant
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
models:
  - google/gemma-3-270m-it
  - debojitbasak/gemma3-270m-personal-assistant-v1
---

# Gemma 3 270M — Base vs Fine-Tuned Personal Assistant

Side-by-side comparison of the base Gemma 3 270M model vs a fine-tuned version
trained on 10k UltraChat 200k samples for 3 epochs.

## What this demo shows
- **Left panel:** `google/gemma-3-270m-it` — original weights, no fine-tuning
- **Right panel:** `debojitbasak/gemma3-270m-personal-assistant-v1` — SFT on UltraChat

## How to use
Type any instruction or question in the prompt box and click **Compare**.

## Training details
- **Base model:** google/gemma-3-270m-it
- **Dataset:** HuggingFaceH4/ultrachat_200k (10k samples)
- **Epochs:** 3
- **Effective batch size:** 16
- **Learning rate:** 2e-5 (cosine schedule)
- **Platform:** Kaggle T4 GPU
