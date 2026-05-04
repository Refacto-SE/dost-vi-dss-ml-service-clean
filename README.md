# DOST VI Decision Support System - Machine Learning Service

<div align="center">

  <p align="center">
    <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" alt="Python" width="56" />
    &nbsp;&nbsp;&nbsp;&nbsp;
    <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/fastapi/fastapi-original.svg" alt="FastAPI" width="56" />
    &nbsp;&nbsp;&nbsp;&nbsp;
    <img src="https://upload.wikimedia.org/wikipedia/commons/0/05/Scikit_learn_logo_small.svg" alt="scikit-learn" width="56" />
    &nbsp;&nbsp;&nbsp;&nbsp;
    <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/numpy/numpy-original.svg" alt="NumPy" width="56" />
    &nbsp;&nbsp;&nbsp;&nbsp;
    <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/pandas/pandas-original.svg" alt="pandas" width="56" />
  </p>

  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12+-blue" alt="Python" />
    <img src="https://img.shields.io/badge/FastAPI-REST%20API-green" alt="FastAPI" />
    <img src="https://img.shields.io/badge/scikit--learn-ML-orange" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-blueviolet" alt="NumPy" />
    <img src="https://img.shields.io/badge/pandas-Data%20Processing-lightgrey" alt="pandas" />
  </p>

  <p align="center">
    Machine learning inference service for the <strong>DOST VI Decision Support System</strong>, providing AI-driven predictions and recommendations for project proposal evaluation.
  </p>

</div>

---

## 📖 Overview

The ML service is a specialized Python-based API that handles all machine learning operations for the Decision Support System, including model training, inference, and recommendation generation.

**System Architecture Role:**

- Internal service consumed exclusively by the NestJS backend
- Performs ML model inference for proposal evaluation
- Generates AI-driven recommendations based on historical data
- Manages model lifecycle (training, versioning, deployment)
- Isolated from direct frontend or external access

**Key Features:**

- FastAPI-based REST endpoints for prediction and recommendations
- Serialized model storage using `.pkl` files
- Scalable inference pipeline
- LLM-powered action items and analysis summaries via local Ollama (with automatic rule-based fallback)
- Internal authentication for secure backend communication
- Comprehensive error handling and logging

---

## 🎯 Core Responsibilities

**What this service does:**

- Train and retrain machine learning models
- Load and manage serialized ML models
- Perform real-time inference for proposal predictions
- Generate AI-based recommendations
- Expose FastAPI endpoints for backend consumption
- Handle model versioning and updates

**What this service does NOT do:**

- Store training datasets in the repository (managed externally)
- Handle end-user authentication (backend responsibility)
- Serve as a public-facing API
- Persist evaluation data (backend responsibility)

---

## 🔐 Security Model

This service operates as an **internal-only API** with the following security measures:

- REST-based communication with the backend only
- Authentication via shared secret key
- Network isolation (not exposed to public internet)
- Request validation and rate limiting

**Required Environment Variable:**

```env
ML_SERVICE_AUTH_KEY=your_secure_internal_key
```

> 🔒 This service must only be accessible by the NestJS backend — never directly from the frontend or external clients

---

## 🛠️ Tech Stack

| Technology                | Purpose                          |
| ------------------------- | -------------------------------- |
| **Python**                | Programming language (3.12-3.14) |
| **FastAPI**               | High-performance API framework   |
| **scikit-learn**          | Machine learning algorithms      |
| **PyTorch**               | Deep learning framework          |
| **Sentence Transformers** | Text embeddings (BERT)           |
| **spaCy**                 | NLP processing pipeline          |
| **Ollama**                | Local LLM inference server       |
| **pandas**                | Data manipulation and analysis   |
| **NumPy**                 | Numerical computing              |
| **Poetry**                | Dependency management            |
| **pytest**                | Testing framework                |
| **ruff**                  | Linting and formatting           |
| **Docker**                | Containerization                 |

---

## 📁 Project Structure

```
.
├── app/
│   ├── core/                # Core configuration and shared logic
│   ├── ml/                  # ML training
│   ├── models/              # ML models and model-loading logic
│   ├── routers/             # FastAPI route definitions
│   ├── schemas/             # Request/response Pydantic schemas
│   ├── services/            # Business logic and ML operations
│   ├── tests/               # Unit and integration tests
│   ├── utils/               # Utility functions
│   ├── main.py              # FastAPI application entry point
│   └── __init__.py
```

---

## 📋 Prerequisites

Before running this service locally, ensure you have:

- **Python**: 3.12 to 3.14
- **Poetry**: Latest version for dependency management
- **Tesseract OCR**: Required for PDF extraction and OCR parsing
  - **macOS:** `brew install tesseract tesseract-lang`
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr tesseract-ocr-eng`
  - **Windows:** Download the installer from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- **Docker**: Optional, for containerized deployment

---

## ⚙️ Environment Variables

Create a `.env` file in the root directory based on `.env.example`:

```bash
cp .env.example .env
```

| Variable              | Default                                  | Required | Description                                                               |
| --------------------- | ---------------------------------------- | :------: | ------------------------------------------------------------------------- |
| `ML_SERVICE_AUTH_KEY` | —                                        |    ✅    | Shared Bearer token between this service and the NestJS backend           |
| `APP_NAME`            | `DOST VI DSS ML Service`                 |          | Application display name                                                  |
| `APP_VERSION`         | `0.2.1`                                  |          | Application version                                                       |
| `DEBUG`               | `False`                                  |          | Enable debug mode                                                         |
| `LOG_LEVEL`           | `INFO`                                   |          | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`)                       |
| `MAX_FILE_SIZE_MB`    | `100`                                     |          | Maximum upload file size in MB                                            |
| `MODEL_PATH`          | `trained_models/`                        |          | Path to trained `.pkl` model files                                        |
| `ENABLE_BERT`         | `True`                                   |          | Enable BERT/Sentence Transformer embeddings                               |
| `BERT_MODEL_NAME`     | `sentence-transformers/all-MiniLM-L6-v2` |          | Sentence Transformer model to use                                         |
| `BERT_BATCH_SIZE`     | `32`                                     |          | Batch size for BERT inference                                             |
| `BERT_DEVICE`         | _(auto)_                                 |          | Device for BERT inference: `cpu`, `cuda`, `mps`, or blank for auto-detect |
| `ENABLE_SPACY`        | `False`                                  |          | Enable spaCy NLP pipeline (only needed for data processing scripts)       |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`                 |          | Ollama server URL                                                         |
| `OLLAMA_MODEL`        | `granite3.3`                             |          | Ollama model to use for LLM generation                                    |
| `OLLAMA_TIMEOUT`      | `120.0`                                  |          | Ollama request timeout in seconds                                         |

> ⚠️ Never commit `.env` files to version control
> ⚠️ `ML_SERVICE_AUTH_KEY` must match the value configured in the backend

---

## 🚀 Quick Start

### Local Development

1. **Install Poetry**

   **macOS/Linux:**

   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```

   **Windows (PowerShell):**

   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
   ```

2. **Install dependencies**

   ```bash
   # Install all dependencies (recommended)
   poetry install --no-root

   # Install without ML dependencies (faster, for dev-only work)
   poetry install --no-root --without ml

   # Install only dev dependencies
   poetry install --no-root --only dev
   ```

3. **Set up environment variables**

   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. **Set up pre-commit hooks** (optional but recommended)

   ```bash
   poetry run pre-commit install
   ```

5. **Set up Ollama** (optional but recommended for AI-powered recommendations)

   The service uses a local [Ollama](https://ollama.com) instance to generate LLM-powered action items and analysis summaries. If Ollama is unavailable, the service automatically falls back to rule-based generation — no errors are thrown.

   **Install Ollama:**

   ```bash
   # macOS / Linux
   curl -fsSL https://ollama.com/install.sh | sh
   ```

   Or download the installer from [ollama.com](https://ollama.com/download).

   **Pull the required model:**

   ```bash
   ollama pull granite3.3
   ```

   > 💡 The default model is `granite3.3`. You can override this by setting `OLLAMA_MODEL` in your `.env` file (e.g., `OLLAMA_MODEL=llama3.2`).

   **Start the Ollama server** (runs automatically on macOS after install; start manually if needed):

   ```bash
   ollama serve
   ```

   Verify it is running:

   ```bash
   curl http://localhost:11434/api/tags
   ```

   **Configure in `.env`** (optional — defaults shown):

   ```env
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=granite3.3
   OLLAMA_TIMEOUT=120.0
   ```

6. **Start the service**

   ```bash
   poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

7. **Verify the service**

   ```
   GET http://localhost:8000/
   ```

   Expected response:

   ```json
   {
     "message": "DOST VI Decision Support System - ML Service",
     "status": "operational",
     "version": "1.0.0"
   }
   ```

### Development Scripts

| Command                                    | Description                      |
| ------------------------------------------ | -------------------------------- |
| `poetry run uvicorn app.main:app --reload` | Start dev server with hot reload |
| `poetry run pytest`                        | Run all tests                    |
| `poetry run pytest -v`                     | Run tests with verbose output    |
| `poetry run ruff check .`                  | Run linting checks               |
| `poetry run ruff check . --fix`            | Auto-fix linting issues          |
| `poetry run ruff format .`                 | Format code                      |

### Data Processing Scripts

The project includes custom Poetry scripts for data preprocessing, cleaning, and NLP processing.

#### 1. Data Insertion — Project Proposals

Extract project details from raw PDF and DOCX documents:

```bash
poetry run extraction
```

**What it does:**
- Reads `.pdf` and `.docx` proposal files from `app/ml/data/raw/proposals/`
- Extracts project information (costs, workers, aspects, etc.)
- Validates extracted data
- Saves valid extractions to CSV
- Logs failed extractions with detailed error messages

**Steps:**
1. Copy all `.pdf` / `.docx` proposal documents into `app/ml/data/raw/proposals/`
2. Run `poetry run extraction`
3. Successfully extracted data goes to `data.csv`
4. Failed extractions go to a failed extraction CSV with validation errors

#### 2. Data Insertion — Repayment Excel Sheets

Merge refund labels into the extracted dataset before cleaning:

```bash
poetry run labeling
```

**What it does:**
- Auto-discovers `.xlsx` files in `app/ml/data/raw/repayments/`
- Extracts the Rate of Refund and Status of Refund columns
- Merges labels with the intermediate extracted CSV (default `data.csv`)
- Writes a labeled CSV dataset (default `labeled.csv`) that the cleaning step consumes

**Steps:**
1. Copy the per-province repayment workbooks (`.xlsx`) into `app/ml/data/raw/repayments/`
2. Run `poetry run labeling`

#### 3. Cleaning

Clean and transform preprocessed data:

```bash
poetry run cleaning
```

**What it does:**

- Loads preprocessed CSV data
- Applies data cleaning transformations
- Handles missing values and outliers
- Prepares data for model training
- Exports cleaned dataset

#### Data Synthesis

Generate synthetic low/medium viability rows and save augmented CSV:

```bash
poetry run data-synthetize [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--num-degraded N` | `0` | Rule-based degraded rows to generate |
| `--num-llm N` | `45` | LLM-generated rows via Ollama |
| `--num-template N` | `15` | Deterministic template-stamped rows |
| `--skip-llm` | — | Skip Ollama; use only rule-based + template rows |
| `--skip-template` | — | Skip template generation |
| `--output PATH` | _(auto)_ | Override output CSV path |

**What it does:**
- Augments the cleaned labeled dataset with synthetic proposals.
- Balances class distribution for machine learning training.

**Input:** `app/ml/data/csvs/labeled_cleaned.csv`
**Output:** `app/ml/data/csvs/labeled_cleaned_augmented.csv`

#### NLP Processing

Run NLP pipeline for text processing and embedding generation:

```bash
poetry run nlp
```

**What it does:**

- Processes text data through spaCy pipeline
- Generates BERT embeddings using Sentence Transformers
- Performs sentence tokenization, word tokenization, and POS tagging
- Saves processed data with NLP features to CSV

#### NLP PCA Reduction

Run dimensionality reduction on NLP embeddings:

```bash
poetry run nlp-pca
```

**What it does:**

- Applies Principal Component Analysis (PCA) to BERT embeddings
- Reduces embedding dimensions for improved model performance
- Generates PCA models for each aspect category
- Saves dimensionality-reduced embeddings for training

**Configuration:**

- Extraction script: `app/ml/data/extraction/main.py`
- Cleaning script: `app/ml/data/cleaning/main.py`
- Labeling script: `app/ml/data/labeling/main.py`
- NLP script: `app/ml/nlp/main.py`
- NLP PCA script: `app/ml/nlp/pca.py`
- Defined in `pyproject.toml` under `[tool.poetry.scripts]`

---

## 🐳 Running with Docker

### Build the Docker Image

```bash
docker build -t dost-vi-dss-ml-service .
```

### Run the Container

```bash
docker run -p 8000:8000 \
  -e ML_SERVICE_AUTH_KEY="your_secure_key" \
  -v $(pwd)/trained_models:/app/trained_models \
  dost-vi-dss-ml-service
```

### Access the Service

```
http://localhost:8000
```

**Docker Notes:**

- Port `8000` inside the container maps to port `8000` on the host
- Volume mount for `trained_models/` allows model updates without rebuilding
- For multi-service deployment, refer to the deployment repository's Docker Compose configuration

---

## 📦 Poetry Commands Reference

| Command                             | Description                              |
| ----------------------------------- | ---------------------------------------- |
| `poetry install`                    | Install all dependencies                 |
| `poetry install --no-root`          | Install dependencies without the project |
| `poetry add <package>`              | Add a production dependency              |
| `poetry add --group dev <package>`  | Add a development dependency             |
| `poetry remove <package>`           | Remove a dependency                      |
| `poetry update`                     | Update all dependencies                  |
| `poetry update <package>`           | Update specific package                  |
| `poetry run <command>`              | Run command in virtual environment       |
| `poetry shell`                      | Activate virtual environment shell       |
| `poetry lock`                       | Update `poetry.lock` file                |
| `poetry export -f requirements.txt` | Export to `requirements.txt`             |

---

## 🧪 Testing

### Run All Tests

```bash
poetry run pytest
```

### Run Tests with Coverage

```bash
poetry run pytest --cov=app --cov-report=html
```

### Run Specific Test File

```bash
poetry run pytest app/tests/test_predictions.py
```

---

## 🔧 Code Quality

### Linting

```bash
# Check for issues
poetry run ruff check .

# Auto-fix issues
poetry run ruff check . --fix
```

### Formatting

```bash
# Format all files
poetry run ruff format .

# Check formatting without changes
poetry run ruff format . --check
```

### Pre-commit Hooks

Pre-commit hooks automatically run quality checks before each commit:

```bash
# Install hooks
poetry run pre-commit install

# Run manually
poetry run pre-commit run --all-files
```

---

## 📡 API Endpoints

### Health Check

```http
GET /
```

Returns service status and version information.

### Prediction

```http
POST /predict
Authorization: Bearer <ML_SERVICE_AUTH_KEY>
Content-Type: application/json

{
  "proposal_data": { ... }
}
```

### Recommendations

```http
POST /recommend
Authorization: Bearer <ML_SERVICE_AUTH_KEY>
Content-Type: application/json

{
  "proposal_id": "string",
  "context": { ... }
}
```

> 📝 Detailed API documentation is available at `/docs` (Swagger UI) and `/redoc` (ReDoc) when the service is running

---

## 🔄 Model Management

### Model Files

Trained models are stored as `.pkl` files in `trained_models/`:

```
trained_models/
├── proposal_classifier_v1.0.0.pkl
├── recommendation_engine_v1.0.0.pkl
└── ...
```

### Loading Models

Models are loaded on service startup and cached in memory:

```python
from app.services.model_loader import load_model

model = load_model("proposal_classifier", version="v1.0.0")
```

### Model Versioning

- Models follow semantic versioning (e.g., `v1.0.0`)
- Version is specified in environment variables
- Allows rollback to previous model versions

> ⚠️ Training datasets and model files are not stored in this repository — they are managed externally and coordinated with the backend team

---

## 🧪 Quality Assurance

This repository enforces code quality through CI/CD pipelines:

**QA Pipeline** (runs on every push to any branch):

- Automated linting with ruff
- Code formatting validation
- Unit and integration tests
- Type checking with mypy

**Docker Pipeline** (runs on pull requests to `staged` and `main`):

- Docker image build verification
- Container startup checks

**Branching Strategy:**

- Feature branches → `staged` (testing and integration)
- `staged` → `main` (production-ready releases)

All pull requests must pass CI checks before merging.

---

## 🚀 Deployment

Deployment is managed through Docker containers and orchestrated via the infrastructure repository.

**Deployment Checklist:**

- ✅ Update environment variables for production
- ✅ Ensure ML models are accessible
- ✅ Configure internal network isolation
- ✅ Set up monitoring and logging
- ✅ Configure resource limits (CPU, memory)
- ✅ Enable health check endpoints

> 📦 This repository is deployment-ready but does not manage infrastructure directly

---

## 🤝 Contributing

Contributions are welcome! Please read the contributing guidelines before submitting changes:

➡️ **`CONTRIBUTING.md`**

**Development Workflow:**

1. Fork the repository
2. Create a feature branch
3. Make your changes with clear commit messages
4. Run tests and linting
5. Submit a pull request

---

## 📝 Notes

- This project is under active development
- Training data and model files are managed externally
- This service should only be accessed through the backend API
- For issues or questions, please open a GitHub issue
