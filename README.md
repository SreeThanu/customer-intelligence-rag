# AI-Powered Customer Intelligence System

**Hybrid Analytical RAG for Churn Prediction & Sales Insights**

A production-ready Python system that combines machine learning churn prediction, customer segmentation, analytical data processing, retrieval-augmented generation (RAG), and a conversational AI assistant — all accessible through an interactive Streamlit dashboard.

---

## Project Overview

| Capability | Description |
|---|---|
| **Churn Prediction** | RandomForest & XGBoost classifiers trained on the Telco dataset |
| **Customer Segmentation** | KMeans clustering into actionable business segments |
| **Analytical Engine** | Revenue distribution, churn rates, high-risk customer identification |
| **RAG Pipeline** | FAISS vector store + sentence-transformers for contextual document retrieval |
| **Query Router** | Intelligent routing of natural-language queries to ML, analytics, or RAG backends |
| **AI Assistant** | Conversational chat interface that orchestrates all components |
| **Dashboard** | Four-panel Streamlit UI: Sales, Segmentation, Churn, AI Assistant |

---

## Architecture

```
User Query
    │
    ▼
┌──────────────┐
│ Query Router │ ── pattern matching → route classification
└──────┬───────┘
       │
       ├─── ML Prediction ──► trained XGBoost/RandomForest model
       │
       ├─── Analytics ──────► pandas-based revenue & churn analysis
       │
       ├─── RAG Knowledge ──► FAISS retrieval → LLM augmented generation
       │
       └─── Hybrid ─────────► combines multiple backends
              │
              ▼
        LLM Response (OpenAI / Ollama / template fallback)
```

---

## Project Structure

```
customer-intelligence-rag/
├── data/
│   ├── raw/                          # Place Telco CSV here
│   └── processed/                    # Auto-generated processed data
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── feature_engineering.ipynb
│   └── churn_model_training.ipynb
├── src/
│   ├── data/                         # Loading, preprocessing, feature engineering
│   ├── analysis/                     # EDA charts, KMeans segmentation
│   ├── models/                       # Training, evaluation, inference
│   ├── explainability/               # Feature importance extraction
│   ├── rag/                          # Knowledge base, embeddings, FAISS, retrieval, pipeline
│   ├── query_router/                 # Intelligent query classification
│   ├── analytics/                    # Sales & churn analytics
│   └── utils/                        # Config, logging
├── app/
│   ├── streamlit_app.py              # Main dashboard entry point
│   └── components/                   # Sales, churn, AI assistant panels
├── vector_store/                     # FAISS index persistence
├── models/                           # Serialized ML models
├── requirements.txt
├── .env
└── README.md
```

---

## Setup Instructions

### 1. Clone and install dependencies

```bash
cd customer-intelligence-rag
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

Edit `.env` with your settings:

```env
# For OpenAI-powered responses:
OPENAI_API_KEY=sk-...
LLM_PROVIDER=openai

# For local Ollama:
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
```

The system works without any LLM configured — it will return knowledge-base context directly as a template response.

### 3. Dataset

Place the [Telco Customer Churn CSV](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) in `data/raw/`:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

If the file is not present, the system automatically generates synthetic data that mirrors the real dataset's statistical properties.

---

## How to Run

### Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

The first run will:
1. Load and preprocess the dataset
2. Engineer features and run segmentation
3. Train and persist ML models
4. Build the FAISS vector index

Subsequent runs load cached models and indices for fast startup.

### Jupyter Notebooks

```bash
cd notebooks
jupyter notebook
```

Run in order:
1. `data_exploration.ipynb` — EDA and visualization
2. `feature_engineering.ipynb` — Feature creation and preprocessing
3. `churn_model_training.ipynb` — Model training, evaluation, explainability

---

## Example Queries (AI Assistant)

| Query | Route |
|---|---|
| *"Predict churn for a customer with 3 months tenure and $80 monthly charge"* | ML Prediction |
| *"What is the overall churn rate?"* | Analytics |
| *"Why are customers leaving?"* | RAG Knowledge |
| *"What retention strategies should we use for high-risk customers?"* | RAG Knowledge |
| *"Which customer segments generate the most revenue?"* | Analytics |
| *"Explain the key drivers of churn and recommend actions"* | Hybrid (Analytics + RAG) |

---

## Key Technologies

| Layer | Technology |
|---|---|
| ML Models | scikit-learn, XGBoost |
| Feature Engineering | pandas, numpy |
| Visualization | matplotlib, seaborn, plotly |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| RAG Orchestration | Custom pipeline (LangChain-compatible) |
| LLM Interface | OpenAI API / Ollama |
| Dashboard | Streamlit |
| Configuration | pydantic-settings, python-dotenv |

---

## Future Improvements

- **Real-time data ingestion** — Connect to live CRM/billing systems via streaming pipelines
- **Advanced LLM integration** — Full LangChain agent with tool-calling for dynamic analytics
- **A/B testing framework** — Test retention strategies with built-in experiment tracking
- **MLflow integration** — Model versioning, experiment tracking, and model registry
- **SHAP explanations** — Deep per-prediction explanations beyond feature importance
- **Multi-tenant support** — Serve multiple business units from a single deployment
- **API layer** — FastAPI service for programmatic access to predictions and analytics
- **Alerting system** — Automated notifications when churn risk spikes for key segments

---

## License

MIT
