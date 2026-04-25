# GitHub Copilot Instructions for DOST VI DSS ML Service

## Project Overview

This is a **Machine Learning Service** for the DOST VI Decision Support System, built with FastAPI and Python 3.12+. The service provides AI-driven predictions and recommendations for project proposal evaluation.

**Key Context:**

- Internal service consumed exclusively by NestJS backend
- Follows NestJS-inspired modular architecture adapted for Python/FastAPI
- Uses scikit-learn for ML models, stored as `.pkl` files
- Poetry for dependency management
- No direct frontend or external access

---

## Architecture Principles

### 1. **NestJS-Inspired Module Structure**

Follow a strict modular architecture:

```
app/modules/<feature>/
├── controllers/       # Route handlers (APIRouter)
├── services/          # Business logic
└── dto/              # Data Transfer Objects (Pydantic models)
```

**When creating new features:**

- Create a new module directory under `app/modules/`
- Implement controller → service → DTO pattern
- Export the router in `__init__.py`
- Register router in `app/main.py`

### 2. **Naming Conventions**

- **Files**: `snake_case` (e.g., `evaluation_controller.py`)
- **Classes**: `PascalCase` (e.g., `EvaluationService`)
- **Functions**: `snake_case` (e.g., `evaluate_project`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `API_KEY_HEADER`)
- **Router variables**: Always name as `router` in controllers

### 3. **Code Organization Rules**

**Controllers (`*_controller.py`):**

- Use `APIRouter` from FastAPI
- Define routes using decorators (`@router.post`, `@router.get`, etc.)
- Keep controllers thin - delegate to services
- Always include proper HTTP status codes
- Use dependency injection for services

```python
from fastapi import APIRouter, Depends, HTTPException, status
from app.modules.feature.services.feature_service import FeatureService

router = APIRouter()

@router.post("/endpoint", status_code=status.HTTP_201_CREATED)
async def create_resource(request: RequestDTO):
    return await FeatureService.method(request)
```

**Services (`*_service.py`):**

- Contain all business logic
- Should be class-based with static or class methods
- Handle data validation, transformation, and ML operations
- Raise appropriate exceptions
- Should be independent of HTTP concerns

```python
class FeatureService:
    @staticmethod
    async def perform_operation(data: RequestDTO) -> ResponseDTO:
        # Business logic here
        pass
```

**DTOs (`dto/*.py`):**

- Use Pydantic models for all request/response schemas
- Place in module-specific `dto/` directory OR shared `app/schemas/`
- Include field validation and examples
- Use `Field` for additional constraints

```python
from pydantic import BaseModel, Field

class RequestDTO(BaseModel):
    field: str = Field(..., description="Field description")

    class Config:
        json_schema_extra = {
            "example": {"field": "value"}
        }
```

---

## Technology Stack Requirements

### Core Dependencies

- **FastAPI 0.123.10**: Web framework
- **Uvicorn 0.38.0**: ASGI server
- **Pydantic 2.12.5**: Data validation and settings
- **Python ≥3.12, <3.15**

### ML Dependencies (Group: `ml`)

- **pandas 2.3.3**: Data manipulation
- **numpy 2.3.5**: Numerical computing
- **scikit-learn 1.7.2**: ML models
- **scipy 1.16.3**: Scientific computing
- **torch ^2.9.1**: Deep learning (PyTorch)
- **sentence-transformers ^5.2.0**: Text embeddings
- **pymupdf-layout ^1.26.6**: PDF processing

### Dev Dependencies

- **pytest 9.0.2**: Testing
- **mypy 1.19.0**: Type checking
- **ruff 0.14.8**: Linting and formatting
- **pre-commit 4.5.0**: Git hooks

**When adding new dependencies:**

- Use `poetry add <package>` for production dependencies
- Use `poetry add --group dev <package>` for dev dependencies
- Use `poetry add --group ml <package>` for ML-specific packages
- Update both `pyproject.toml` and `requirements.txt`

---

## Code Style Guidelines

### 1. **Type Hints**

Always use type hints for function parameters and return values:

```python
from typing import Optional, List, Dict

def process_data(items: List[str], config: Optional[Dict] = None) -> Dict[str, any]:
    pass
```

### 2. **Async/Await**

Use `async`/`await` for I/O-bound operations:

```python
async def fetch_data() -> DataModel:
    # I/O operations
    return data
```

### 3. **Error Handling**

Use FastAPI's `HTTPException` for HTTP errors:

```python
from fastapi import HTTPException, status

if not resource:
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Resource not found"
    )
```

### 4. **Logging**

Use structured logging from `logging_interceptor.py`:

```python
import logging

logger = logging.getLogger(__name__)
logger.info("Processing request", extra={"data": data})
```

### 5. **Docstrings**

Use Google-style docstrings:

```python
def function_name(param1: str, param2: int) -> bool:
    """Brief description of function.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When validation fails
    """
    pass
```

---

## ML-Specific Guidelines

### 1. **Model Loading**

- Store trained models in `trained_models/` directory
- Use `.pkl` extension for serialized models
- Load models lazily or at startup
- Cache loaded models in memory

```python
import pickle
from pathlib import Path

MODEL_PATH = Path("trained_models/model.pkl")

def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)
```

### 2. **Data Processing**

- Place data preprocessing in `app/ml/data/`
- Separate raw data, cleaning, and preprocessing
- Use pandas for data manipulation
- Use numpy for numerical operations

### 3. **Feature Engineering**

- Implement features in `app/ml/features/`
- Keep feature extraction separate from models
- Document feature transformations

### 4. **Model Inference**

- Implement in service layer, not controllers
- Validate input data before inference
- Return structured Pydantic models
- Handle prediction errors gracefully

---

## Testing Guidelines

### 1. **Test Structure**

- Place tests in `app/tests/`
- Name test files as `test_<feature>.py`
- Use pytest fixtures for common setup

```python
import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
```

### 2. **Test Coverage**

- Write tests for all service methods
- Test edge cases and error conditions
- Mock external dependencies and ML models

---

## API Design Guidelines

### 1. **Endpoint Patterns**

Follow RESTful conventions:

- `POST /api/v1/evaluate` - Create/evaluate
- `GET /health` - Health checks (no version prefix)

### 2. **Response Format**

Use consistent response structures:

```python
{
    "status": "success",
    "data": { ... },
    "message": "Optional message"
}
```

For errors:

```python
{
    "detail": "Error message",
    "status_code": 400
}
```

### 3. **Versioning**

- Use URL path versioning: `/api/v1/`
- Update version in `app/main.py` when making breaking changes

---

## Security Guidelines

### 1. **Authentication**

- Implement guards in `app/common/guards/`
- Use dependency injection for auth checks
- Reference `auth_guard.py` for API key verification

### 2. **Input Validation**

- Always validate input using Pydantic models
- Sanitize user input before processing
- Use Field validators for complex validation

### 3. **Environment Variables**

- Store sensitive config in `.env` file
- Use `pydantic-settings` for configuration
- Never commit `.env` to version control

---

## Development Workflow

### 1. **Running the Service**

```bash
# Development mode with auto-reload
poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
poetry run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. **Running Tests**

```bash
poetry run pytest
poetry run pytest -v  # Verbose mode
poetry run pytest --cov  # With coverage
```

### 3. **Code Quality**

```bash
poetry run ruff check .  # Linting
poetry run ruff format .  # Formatting
poetry run mypy app/  # Type checking
```

### 4. **Pre-commit Hooks**

- Install: `poetry run pre-commit install`
- Pre-commit will run ruff, mypy before commits

---

## Common Patterns

### 1. **Adding a New Module**

```python
# 1. Create directory structure
app/modules/feature/
├── __init__.py
├── controllers/
│   └── feature_controller.py
├── services/
│   └── feature_service.py
└── dto/
    └── feature_dto.py

# 2. Implement controller
# app/modules/feature/controllers/feature_controller.py
from fastapi import APIRouter
router = APIRouter()

@router.post("/endpoint")
async def handler():
    pass

# 3. Export in module __init__.py
# app/modules/feature/__init__.py
from app.modules.feature.controllers.feature_controller import router as feature_router

# 4. Register in main.py
# app/main.py
from app.modules.feature import feature_router
app.include_router(feature_router, prefix="/api/v1", tags=["Feature"])
```

### 2. **Adding a Middleware/Interceptor**

```python
# app/common/interceptors/custom_interceptor.py
from starlette.middleware.base import BaseHTTPMiddleware

class CustomInterceptor(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        # Before request
        response = await call_next(request)
        # After request
        return response

# Register in main.py
from app.common.interceptors.custom_interceptor import CustomInterceptor
app.add_middleware(CustomInterceptor)
```

### 3. **Using Guards**

```python
from fastapi import Depends
from app.common.guards.auth_guard import verify_api_key

@router.post("/protected", dependencies=[Depends(verify_api_key)])
async def protected_endpoint():
    pass
```

---

## Documentation

### 1. **API Documentation**

- Auto-generated at `/docs` (Swagger UI)
- Auto-generated at `/redoc` (ReDoc)
- Include docstrings in route handlers
- Use Pydantic schema examples

### 2. **Code Comments**

- Comment complex logic
- Explain "why" not "what"
- Update comments when changing code

### 3. **README Updates**

- Keep README.md up to date
- Document new features and endpoints
- Update architecture diagrams as needed

---

## Common Gotchas

1. **Poetry vs pip**: Always use `poetry add`, not `pip install`
2. **Async consistency**: If one function in a chain is async, prefer async throughout
3. **Router naming**: Always name the router variable as `router` in controllers
4. **Import paths**: Use absolute imports from `app.*`, not relative imports
5. **Pydantic v2**: We use Pydantic 2.x - `Config` is now `model_config`
6. **Type hints**: Required for mypy compliance - don't skip them

---

## Quick Reference

### Project Commands

```bash
# Install dependencies
poetry install

# Run service
poetry run uvicorn app.main:app --reload

# Run tests
poetry run pytest

# Run data preprocessing
poetry run preprocess

# Run data cleaning
poetry run cleaning

# Format code
poetry run ruff format .

# Type check
poetry run mypy app/
```

### Important Files

- `app/main.py` - Application entry point
- `app/core/config.py` - Configuration management
- `pyproject.toml` - Dependencies and project metadata
- `logging.toml` - Logging configuration
- `.env` - Environment variables (not in repo)

---

## Questions to Ask Before Generating Code

1. **Which module does this belong to?** (health, evaluation, retrain, etc.)
2. **Is this a controller, service, or DTO?**
3. **Does this need authentication/authorization?**
4. **Should this be async?**
5. **What HTTP status code is appropriate?**
6. **What error cases need to be handled?**
7. **Does this need logging?**
8. **Are there existing patterns I should follow?**

---

## Final Notes

- **Consistency is key**: Follow existing patterns in the codebase
- **Module isolation**: Keep modules independent and self-contained
- **Type safety**: Leverage Python's type system with mypy
- **Testing first**: Write tests for new functionality
- **Documentation**: Update docs when adding features
- **Security**: Validate all inputs, protect sensitive data
- **Performance**: Use async for I/O, cache models, optimize ML pipelines

When in doubt, refer to existing modules (health, evaluation, retrain) as examples.
