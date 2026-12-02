# Atina AI Intelligent Capability Locator (ICL-1) Design Document

This document serves as the central specification for the Intelligent Capability Locator v1 (ICL-1). It outlines the architecture, training pipeline, deployment strategies, and versioning for routing user intents to the correct capability instances.

## 1. The Problem Statement

**Challenge:** Modern AI customer support agents often suffer from capability overload, where a single LLM prompt must handle retrieval, tool execution, escalation routing, and general conversation. This leads to high latency, hallucination, and poor tool selection, especially in businesses with high conversation volume like E-commerce and SaaS.

**Solution:** ICL-1 acts as an ultra-fast, lightweight orchestrator. Its sole responsibility is to classify an incoming user message into one (or more) of six universal Capability Types (Layer A). Once classified, the system routes the request to the specific, customer-defined Capability Instance (Layer B) without ICL-1 needing to know the implementation details of those instances. This separation of concerns enables high accuracy, low latency, and infinite scalability across different customer verticals.

## 2. Capabilities & Constraints

### What ICL-1 Should Do:
* **Classify Intelligently:** Accurately map user utterances to the six universal Layer A capabilities.
* **Support Multi-Intent:** Detect when a user's message spans multiple capabilities (e.g., "Where is my order and what is your return policy?" -> `ACTION` + `KNOWLEDGE`).
* **Operate Fast:** Execute inference in under 50ms to ensure real-time orchestration without user-perceptible delay.

### What ICL-1 Should NOT Do:
* **Generate Responses:** ICL-1 does not generate chat responses, apologies, or answers.
* **Extract Entities:** It does not extract order IDs, names, or amounts (handled by subsequent modules or LLM calls).
* **Execute Tools:** It does not query databases or APIs.

## 3. Capability Types (Layer A)

The six universal capabilities never change per customer.

1. **KNOWLEDGE:** FAQs, policies, documentation, support notes, brand info. 
   * *Example:* "What is your return policy?"
2. **COMMERCE:** Product discovery, pricing, availability, upselling, catalog search.
   * *Example:* "Show me laptops under ₦200k"
3. **ACTION:** Order lookup, account status, read-only live tool queries.
   * *Example:* "Where is my order?"
4. **ESCALATION:** Human handoff, urgent flag, complaint detection, out-of-scope handling.
   * *Example:* "I need to speak to someone now."
5. **CLARIFICATION:** Ambiguous input, multi-intent messages, missing context.
   * *Example:* "Help me."
6. **GENERAL_CHAT:** Greetings, small talk, appreciation, session close, off-topic.
   * *Example:* "Hello!"

## 4. Multi-Capability Routing

When ICL-1 detects multiple intents, the orchestrator applies the customer-configured Layer B instances in priority order:
1. **Knowledge Base** (Priority 1)
2. **Product Feed** (Priority 2)
3. **Live Tool** (Priority 3)

The orchestrator splits the execution, processes the highest priority capability first, and seamlessly blends the results or executes them sequentially depending on the conversational UX design.

## 5. Dataset Format and Labeling Rules

The dataset (`atina_icl1_dataset_v2.jsonl`) contains examples stored as JSON objects.
* **Rules:**
  * Texts are sanitized and lowercased during training preparation.
  * Labels are multi-hot encoded against the 6 fixed classes.
  * `vertical` represents domain (saas, ecommerce, fintech, logistics) to ensure robust generalization.
  * Ambiguous queries lacking explicit nouns (e.g., "Cancel it") map to `CLARIFICATION`, requiring a context marker to avoid model confusion.

## 6. Training Pipeline

**Model Choice:** `paraphrase-MiniLM-L3-v2` (17MB). Chosen for exceptional speed-to-performance ratio in semantic tasks.
**Loss Function:** `BCEWithLogitsLoss` using a Sigmoid head for multi-label classification.
**Hardware Profile (Dell Latitude 5590):**
* CPU: Intel i7-8650U (4 cores)
* GPU: NVIDIA GeForce MX130 (2GB VRAM, Maxwell Architecture).
* *Note:* Training was performed on CPU (i7-8650U) using the `torch` CPU-only build. The MX130's 2GB VRAM was insufficient for reliable GPU training, and the 17MB model trains efficiently on CPU (~37 minutes for 3 epochs).
* **Batch Strategy:** Batch size of `16` with gradient accumulation of `4` steps to achieve an effective batch size of `64` without OOM errors.

### Training Output
* **PyTorch Model:** `./icl1_model/` (full weights + tokenizer, used for further fine-tuning iterations).
* **ONNX Model:** `./icl1_model_onnx/model.onnx` (~66MB, exported via `optimum-cli`). This is the deployment artifact.
* **Training Loss (Final):** 0.1997 (Epoch 3).
* **Total Training Steps:** 504 (3 epochs × 168 steps/epoch).

## 7. Evaluation Metrics & Benchmarks

The model was successfully fine-tuned on the v2 balanced dataset (11.8k examples) with the following production-ready metrics:

### Accuracy Metrics (ICL-1)
- **F1 Score (Macro):** 0.973 (Exceeds >0.90 target)
- **F1 Score (Micro):** 0.973
- **Precision (Micro):** 0.994 (Demonstrates extremely high confidence, minimizing false positive routing)
- **Recall (Micro):** 0.953

### Latency / Speed Metrics

For an accurate representation of system performance versus user experience, we track both **Core Execution Latency** (the internal time taken to execute the logic/model) and **Total API Round-Trip Latency** (the Postman/client response time, which includes network transit, HTTP protocol overhead, and DNS lookup).

**1. Legacy Keyword Approach (Regex-Based):**
- **Core Execution Latency:** ~10ms
- **Total API Round-Trip Latency:** ~37ms
- *Note:* While exceptionally fast due to zero ML overhead, this approach is brittle against synonyms, complex multi-intent sentences, and edge cases.

**2. ICL-1 Raw Inference Speed (PyTorch / CPU-Only):**
During evaluation on the Dell Latitude i7-8650U (without ONNX optimization), the model recorded:
- **Throughput:** ~43.78 samples per second.
- **Raw Inference Latency:** ~22.8ms per request.

**3. ICL-1 Real-World API Speed (ONNX / Flask):**
Tested via Postman hitting the local Flask API endpoint:
- **Total API Round-Trip Latency:** ~102ms per request.

**Conclusion on Speed:** 
A 102ms full HTTP round-trip is extremely fast for an LLM-based router. While the legacy keyword approach is technically faster (37ms round-trip), ICL-1 offers vastly superior semantic understanding and accuracy. Because the core model inference takes only ~22.8ms, the remaining overhead (Python's tokenizer, Flask's web server, and network transit) is acceptable. In production, this guarantees the routing orchestration step will still feel virtually instantaneous to the end user.

**4. End-to-End System TTFR (Time to First Response):**
After integration into the full orchestrator, measuring the complete pipeline including validation, recording, data-ingestion, classification, and final AI response generation:

* **Legacy Keyword Search Approach:**
  * Text mode - 3.66s *(prompt: "Show me your available women dresses")*
  * Avatar mode - 19.34s *(prompt: "what is your return policy")*

* **ICL-1 Approach:**
  * Text mode - 5.75s *(prompt: "Show me your available women dresses")*
  * Avatar mode - 16.22s *(prompt: "what is your return policy")*

*Takeaway:* While the legacy keyword search is slightly faster on simple first prompts with no history, its accuracy is not production-ready. The ICL-1 orchestration introduces a minor 1-2 second delay on simple requests but proves faster, highly accurate, and much more resilient on complex queries or when processing significant conversation history.

## 8. Deployment Plan

**Selected Strategy:** Flask Microservice on Render.

### Why Flask (Server-Side) Over Transformers.js (Client-Side)
Both paths were evaluated:
* **Transformers.js** offers zero server costs and sub-10ms inference after initial load, but requires clients to download the ~66MB ONNX model on first visit. On mobile networks or poor connectivity, this blocks the initial chat experience and consumes user bandwidth — an unacceptable trade-off for a customer support widget that must feel instant.
* **Flask on Render** keeps the model server-side, hides IP, enables centralized versioning, and fits natively into the existing Atina AI microservice architecture. Cold-start latency on Render's free tier (15-min sleep) can be mitigated with a keep-alive cron or a basic paid tier ($7/mo).

### Architecture
* **Project:** `icl-api/` (separate repository from the training codebase).
* **Endpoint:** `POST /api/v1/route` — accepts `{"text": "user message"}`, returns `{"capabilities": ["COMMERCE", "ACTION"], "confidence": {...}}`.
* **Runtime:** ONNX Runtime (CPU) via Flask, deployed on Render as a Docker or native Python service.
* **Model Loading:** The ONNX model is loaded once at startup and kept in memory for all subsequent requests.

## 9. Versioning Strategy

* **v1.x.x (Data Updates):** Minor version bumps for retraining on new data (e.g., adding a new vertical's vocabulary).
* **v2.x.x (Architecture Updates):** Major version bumps for changing the base model (e.g., moving to an L6 model or adding a 7th universal capability).
* **Artifact Tracking:** Model weights (`.onnx`) and the exact dataset snapshot (`.jsonl`) must share identical git tags.

## 10. Feedback Loop

1. **Log Collection:** The orchestrator logs the user utterance, the predicted capabilities, and the final capability actually executed (or corrected by human fallback).
2. **Active Learning:** Utterances with low confidence scores (all sigmoid outputs < 0.6) are flagged for human review.
3. **Retraining:** Weekly cron jobs pull flagged, manually labeled data into the dataset, run the augmentation script to balance, and re-trigger fine-tuning.
