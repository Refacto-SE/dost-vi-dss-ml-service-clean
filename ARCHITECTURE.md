# Architecture

FastAPI service with modular design for ML-powered project evaluation.

---

## Project Structure

```
app/
├── main.py                    # Application entry point
├── core/                      # Core configuration
│   └── config.py
├── common/                    # Shared utilities
│   ├── guards/               # Authentication guards
│   ├── interceptors/         # Request/response middleware
│   └── exceptions/           # Custom exceptions
├── modules/                   # Feature modules
│   ├── health/               # Health check
│   ├── evaluation/           # Project evaluation
│   └── retrain/              # Retraining workflow
├── models/                    # Data models
└── ml/                        # ML components
    ├── data/                 # Data processing
    └── features/             # Feature engineering
```

---

## Modules

### Health Module

- **Endpoint:** `GET /health`
- **Purpose:** Service health check
- **Components:**
  - Controller: `health_controller.py`
  - Service: `health_service.py`
  - DTO: Health response models

### Evaluation Module

- **Endpoint:** `POST /api/v1/evaluate`
- **Purpose:** Evaluate project proposals
- **Components:**
  - Controller: `evaluation_controller.py`
  - Service: `evaluation_service.py`
  - Extractors: Text, metadata, proponent extraction
  - Evaluators: Technical, financial, marketing, organizational
  - Analyzers: AI summary, score calculation
  - DTO: Request/response models

### Accuracy Module

- **Endpoint:** `GET /api/v1/accuracy`
- **Purpose:** Expose average model accuracy across all deployed base models
- **Components:**
  - Controller: `accuracy_controller.py`
  - Service: `accuracy_service.py`
  - DTO: Accuracy response model

### Retrain Module

- **Endpoint:** `POST /api/v1/retrain`
- **Purpose:** Append engineered labeled records and trigger retraining
- **Components:**
    - Router: `router.py`
    - Service: `service.py`
    - Schemas: `schemas.py`

Retrain flow details:

- Accepts raw organizational fields + raw aspect texts.
- Applies fitted organizational scaler/encoders (`trained_models/organizational_scaler.pkl`).
- Applies BERT embeddings + fitted PCA per aspect (`trained_models/pca_models/{aspect}_pca.pkl`).
- Supports optional per-aspect labels and backfills missing labels from `repayment_rate` thresholds.

---

## Architecture Patterns

### 1. Controllers

Handle HTTP requests and delegate to services.

```python
@router.post("/evaluate")
async def evaluate_project(request: EvaluationRequest):
    return await evaluation_service.evaluate_project(...)
```

### 2. Services

Contain business logic.

```python
class EvaluationService:
    async def evaluate_project(self, ...):
        # business logic
        pass
```

### 3. DTOs (Data Transfer Objects)

Define request/response structure using Pydantic.

```python
class EvaluationRequest(BaseModel):
    proposal_content: str
    tna_content: str
```

### 4. Guards

Protect routes with authentication.

```python
@router.post("/evaluate", dependencies=[Depends(verify_auth_key)])
async def evaluate_project(...):
    pass
```

### 5. Middleware

Cross-cutting concerns like logging.

```python
app.add_middleware(LoggingInterceptor)
```

---

## Module Registration

Modules are registered in `main.py`:

```python
from app.modules import (
    health_router,
    evaluation_router,
    retrain_router,
)

app.include_router(health_router, prefix="", tags=["Health"])
app.include_router(evaluation_router, prefix="/api/v1", tags=["Evaluation"])
app.include_router(retrain_router, prefix="/api/v1", tags=["Retrain"])
```

---

## Evaluation Pipeline

1. **Text Extraction** → Extract text from PDF/DOCX documents
2. **Metadata Extraction** → Parse project and proponent information
3. **Section Evaluation** → Evaluate each project section using trained aspect and organizational models
4. **Weighted Average** → Compute overall score as weighted mean of section scores (weights defined per section in `SECTION_DEFS`)
5. **AI Analysis** → Generate insights and recommendations
6. **Response Assembly** → Build complete response

---

## Running the Service

```bash
# Development
poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production
poetry run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Adding a New Module

1. Create module structure:

```bash
mkdir -p app/modules/new_module/{controllers,services,dto}
```

2. Create DTO (`dto/__init__.py`):

```python
from pydantic import BaseModel

class NewRequest(BaseModel):
    field: str

class NewResponse(BaseModel):
    result: str
```

3. Create Service (`services/new_service.py`):

```python
class NewService:
    async def process(self, data):
        pass

new_service = NewService()
```

4. Create Controller (`controllers/new_controller.py`):

```python`
from fastapi import APIRouter

router = APIRouter()

@router.post("/endpoint")
async def endpoint(request: NewRequest):
return await new_service.process(request)

````

5. Register in `main.py`:

```python
from app.modules.new_module import router as new_router
app.include_router(new_router, prefix="/api/v1", tags=["New"])
````

---

## Authentication

All API endpoints (except `/health`, `/`) require API key:

```
Authorization: Bearer your key
```

Implemented via `verify_auth_key` guard in `app/common/guards/auth_guard.py`.

---

## Key Files

| File                                                    | Purpose                                |
| ------------------------------------------------------- | -------------------------------------- |
| `app/main.py`                                           | Application entry, module registration |
| `app/core/config.py`                                    | Environment configuration              |
| `app/common/guards/auth_guard.py`                       | Authorization authentication           |
| `app/common/interceptors/logging_interceptor.py`        | Request/response logging               |
| `app/modules/evaluation/services/evaluation_service.py` | Main evaluation logic                  |
