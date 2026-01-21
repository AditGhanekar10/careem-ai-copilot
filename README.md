# Careem AI Copilot for Operations & Growth

## Overview
This project is an end-to-end AI + GenAI system designed to simulate how Careem can use machine learning and Retrieval Augmented Generation (RAG) to understand user behavior, explain business metrics, and recommend data-driven actions.

The system combines:
- Classic Machine Learning for prediction
- A GenAI-powered Copilot for explanation and decision support

The goal is not just to predict outcomes, but to **help product and operations teams understand why metrics change and what actions to take**.

---

## Business Problem
Ride cancellations negatively impact user experience, driver earnings, and platform efficiency.

While machine learning models can predict the likelihood of cancellations, they do not explain:
- Why cancellations happen
- Where the problem is concentrated
- What actions or experiments should be run next

This project addresses that gap by combining ML predictions with a GenAI Copilot that explains insights in business-friendly language.

---

## System Architecture

High-level flow:

1. Raw ride data is generated and stored
2. Features are prepared for ML
3. A classification model predicts ride cancellation
4. Internal knowledge (playbooks, past experiments) is stored as documents
5. A vector store enables semantic retrieval (RAG)
6. A lightweight LLM generates contextual explanations and recommendations

This separation ensures scalability, interpretability, and production readiness.

---

## Machine Learning Component

### Objective
Predict whether a ride will be cancelled.

### Model
- Logistic Regression (baseline)
- Pipeline includes:
  - Numeric features: distance, price
  - Categorical encoding: city
  - Train / test split
  - Standard evaluation metrics

### Why this matters
The ML model answers:
> **What is likely to happen?**

It provides a quantitative signal that feeds into the GenAI layer.

---

## GenAI (RAG) Component

### Knowledge Base
The system uses internal-style documents such as:
- Cancellation analysis playbooks
- Past experiment summaries
- Business rules and metrics

These documents represent **institutional memory**, similar to internal Careem documentation.

### Retrieval
- Documents are embedded using sentence-transformer embeddings
- FAISS is used as the vector store
- Semantic search retrieves relevant context based on the question

### Generation
- A lightweight LLM (FLAN-T5) consumes:
  - Retrieved context
  - A structured prompt
- Generates a clear, business-oriented explanation

The GenAI Copilot answers:
> **Why is this happening and what should we do about it?**

---

## Example Use Case

**Question:**
Why are ride cancellations high in Karachi?

**Copilot Response (Example):**
Ride cancellations in Karachi are higher due to greater price sensitivity, especially for long-distance rides. Past experiments show that targeted price discounts for longer trips reduced cancellations without negatively impacting revenue. This suggests pricing adjustments or city-specific experiments could help mitigate the issue.

---

## Alignment with Careem Requirements

This project directly maps to the Careem Data Science and GenAI role by demonstrating:

- Exploratory data analysis and feature engineering
- Classic ML model development and evaluation
- Retrieval Augmented Generation (RAG) systems
- Use of LangChain, FAISS, and HuggingFace models
- Business-focused insights and recommendations
- Scalable, modular system design

The ML model predicts outcomes, while the GenAI Copilot explains root causes and suggests next actions — reflecting real-world product and operations workflows at Careem.

---

## Future Extensions
- Integrate ML prediction probabilities into the GenAI prompt
- Add experiment tracking and automated summaries
- Expose the Copilot via a FastAPI service
- Add observability and prompt tracing for production use
