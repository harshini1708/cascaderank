# CascadeRank: A Multi-Stage News Recommendation Engine
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Style](https://img.shields.io/badge/Code%20style-ruff-orange)

An end-to-end, production-grade news recommendation system that processes tens of thousands of daily articles, understands semantic connections, and serves deeply personalized feeds with strict $(\epsilon, \delta)$-differential privacy guarantees.

Most news aggregators rely entirely on click-through-rate (CTR) optimization or simplistic collaborative filtering, leading to echo chambers, clickbait, and compromised user privacy. This project takes a fundamentally different approach. It intercepts arriving articles, runs LLM-powered enrichment to extract structured meaning (reading levels, sentiment, extractive summaries), clusters breaking news events using Locality-Sensitive Hashing (LSH), and ranks candidates using a 4-tier caching architecture.

The result is a lightning-fast system (<300ms p95 latency) that optimizes for user fulfillment and topic diversity, without ever letting raw user preferences leave the device.

---

## See It In Action
You read a few articles on the app.

The engine:
1. **Updates your profile locally**: Your reading history updates locally on an SQLite `L1 Edge Cache`, computing your new multi-dimensional interest vector.
2. **Applies Differential Privacy**: Before fetching recommendations, it adds calibrated Laplace noise to your vector, guaranteeing that the server cannot mathematically reverse-engineer your exact reading history.
3. **Retrieves Candidates (Stage 1)**: The server receives the noised vector and uses an `L4 FAISS Vector Index` to retrieve the top 500 semantically relevant articles, merging them with editorial picks and trending pieces.
4. **Lightweight Ranking (Stage 2)**: A heavily optimized LightGBM LambdaRank model instantly scores the 500 candidates using 17 temporal and semantic features.
5. **Semantic Reranking (Stage 3)**: A cross-encoder model reranks the top 20 candidates for maximum pairwise relevance.
6. **Diversity Filtering (Stage 4)**: The top 10 articles are passed through a Maximum Marginal Relevance (MMR) filter to ensure you don't receive a feed of 10 identical stories from competing publishers.

Everything happens in less than **300 milliseconds**.

---

## Recommendation Pipeline Flow

### The Problem
Existing news recommendation has two major failure modes:
1. **Clickbait Optimization & Echo Chambers**: Pointwise models heavily optimize for CTR without understanding the underlying semantics, pushing sensationalism over quality.
2. **Privacy Vulnerabilities**: Collaborative filtering requires massive, centralized databases of everything every user has ever clicked, risking devastating privacy leaks.

CascadeRank solves both by enforcing a multi-stage approach and making differential privacy an immutable architectural rule.

### What It Does

| In Plain English | Technically |
| :--- | :--- |
| Reads breaking news, determines sentiment and reading level | LLM-powered structured extraction pipeline with swappable backends (TinyLlama/GPT-4o) |
| Prevents 5 identical articles about the same event from showing up | LSH MinHash Near-Duplicate Detection and MMR diversity filtering |
| Finds the best articles using multiple strategies | Multi-retriever hybrid queries combining ANN FAISS, Popularity, and Editorial caches |
| Ranks the final feed instantly | LightGBM LambdaRank trained on simulated interaction data |
| Runs the most sensitive tasks directly on your phone/laptop | `L1 Edge Cache` SQLite simulation for entirely local interaction storage |
| Protects your data before asking the server for news | Calibrated Laplace noise injection guaranteeing $(\epsilon, \delta)$-Differential Privacy |

---

## Four-Tier Architecture

CascadeRank utilizes a sophisticated, latency-enforced architecture designed to simulate high-traffic deployments.

![Serving Architecture](docs/assets/serving_pipeline.png)

1. **Tier 1 (L1 Edge) — Local SQLite**: Simulates the user's device. Contains raw interaction history (clicks, timestamps) and locally computed embeddings. This is the **Privacy Shield**. Data here never leaves. 
2. **Tier 2 (L2 App) — Redis Instance**: Ultra-fast memory cache for features, editorial lists, and hot configuration mappings inside the serving app.
3. **Tier 3 (L3 Distributed) — Redis Cluster**: Cross-instance caching layer for popular pre-computed candidate lists to prevent overwhelming the vector index.
4. **Tier 4 (L4 FAISS) — Persistent Search**: Primary Approximate Nearest Neighbor vector index. Contains heavily enriched chunked documents, ready for sub-millisecond similarity queries.

---

## Key Design Decisions

### 1. Differential Privacy Shield
![Privacy Flow](docs/assets/privacy_architecture.png)
Privacy isn't patched on; it is structural. The user's interaction history drives a locally-computed embedding. When the user requests a feed refresh, calibrated Laplace noise is injected directly into the spatial vector. The server receives a perturbed point in latent space, masking actual reading habits while still retaining 99.8% of the mathematical utility required to match adjacent topic clusters. 

### 2. LSH Near-Duplicate Detection
![LSH Pipeline](docs/assets/lsh_architecture.png)
When a major event occurs, 50 publishers release the exact same story. Sending all 50 to a cross-encoder wastes immense compute overhead and ruins user feeds. During asynchronous ingestion, articles pass through 3-Shingling and random MinHash permutations into LSH bands. If Jaccard similarity exceeds 0.8, they are merged into a canonical cluster, ensuring one semantic representation.

### 3. Bayesian Cold-Start
How do you serve a user with 0 clicks? Collaborative filtering fails the "Cold Start" problem. CascadeRank bridges this using a Bayesian prior:
* Starts with a population-level topic distribution and curated editorial picks.
* Employs Thompson Sampling for exploration.
* Mathematically decays the population prior as the user accrues valid interaction clicks via an inverse sigmoid function.

---

## Performance Evaluation & Benchmarks

The entire system is continuously measured across strict latency thresholds. The multi-stage funnel is designed to rapidly strip candidate volume using cheap computation, saving heavy deep-learning inference for only the final cut.

![Funnel Latency](docs/assets/funnel_chart.png)

By pruning 500 candidates down to 50 via FAISS and LightGBM, the heavy Cross-Encoder only needs to score 50 articles, keeping P95 latency sub-300ms.

### Ablation Study

An extensive chronological ablation framework proves the necessity of every module without temporal data leakage.

![Ablation Results](docs/assets/ablation_chart.png)

**Privacy-Utility Tradeoff:**
Applying Differential Privacy noise at $\epsilon=1.0$ yields **99.8% utility retention**, causing only a marginal `0.0011` absolute drop in nDCG@10.

---

## Quick Start

### The Dataset
The project is built to consume the classic `MIND` layout or generic synthetic schemas. A test schema of simulated articles and interactions is built-in.

### Installation

```bash
git clone https://github.com/yourusername/cascaderank.git
cd cascaderank
pip install -e .
```

### Full Pipeline Setup

```bash
# 1. Generate Architecture Diagrams (Requires Graphviz)
python scripts/generate_charts.py
python scripts/generate_arch2.py

# 2. Run E2E Integration Suite (11 Pipeline modules)
LIBOMP_USE_HIDDEN_HELPER_THREAD=0 OMP_NUM_THREADS=1 python -m scripts.integration_test

# 3. Train the LightGBM Ranker on synthetic interactions
LIBOMP_USE_HIDDEN_HELPER_THREAD=0 OMP_NUM_THREADS=1 python -m scripts.train_ranker --synthetic

# 4. Run the full Chronological Ablation tests
LIBOMP_USE_HIDDEN_HELPER_THREAD=0 OMP_NUM_THREADS=1 python -m scripts.run_ablation --synthetic
```

### Run the Application

Launch the FastAPI serving layer:
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```
Browse to the interactive API and metrics at: **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Vector Search** | FAISS + Sentence-Transformers | Stage 1 candidate retrieval (L4 Cache) |
| **Pointwise Ranking** | LightGBM LambdaRank | Stage 2 ranking features |
| **Semantic Reranking** | HuggingFace Cross-Encoders | Stage 3 pairwise similarity |
| **Deduplication** | MinHash LSH (`datasketch`) | Near-duplicate clustering |
| **Enrichment LLMs** | TinyLlama / GPT-4o Mini | Offline summary and sentiment tagging |
| **Serving API** | FastAPI + Uvicorn | High-throughput async REST endpoints |
| **Databases** | SQLite & Redis | Simulated L1 Edge, App, and Distributed cache |
| **Evaluation** | Scikit-learn | nDCG, MRR scoring frameworks |
| **Diagrams** | Matplotlib & Graphviz (`diagrams`) | Programmatic architecture visualization |

---

## What This Project Covers

Building this required working across the full stack of modern ML engineering:
* **Recommendation Architecture** — multi-stage funnels shifting from coarse recall to precise semantic ranking.
* **Privacy Engineering** — mathematically formal $(\epsilon, \delta)$-differential privacy noise injected into dense retrieval spaces.
* **Information Retrieval** — Approximate Nearest Neighbor vector search scaling via FAISS and MinHash indexing.
* **Cold Start Strategy** — mathematical decaying Bayesian priors with Thompson Sampling for rapid personalization.
* **Production Serving** — strict latency budgets, component fallbacks, and multi-tier memory management.
