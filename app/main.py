from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.modules import (
    health_router,
    evaluation_router,
    feedback_router,
    retrain_router,
    accuracy_router,
)
from app.common.interceptors.logging_interceptor import (
    LoggingInterceptor,
    initialize_logging,
)
from app.core.config import settings

# Initialize logging from config file
initialize_logging()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="ML Service for Decision Support System - Project Evaluation & Recommendations",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add logging interceptor
app.add_middleware(LoggingInterceptor)

# Register module routers
app.include_router(health_router, prefix="", tags=["Health"])
app.include_router(evaluation_router, prefix="/api/v1", tags=["Evaluation"])
app.include_router(feedback_router, prefix="/api/v1", tags=["Feedback"])
app.include_router(retrain_router, prefix="/api/v1", tags=["Retrain"])
app.include_router(accuracy_router, prefix="/api/v1", tags=["Accuracy"])


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": f"{settings.app_name} is running",
        "version": settings.app_version,
        "docs": "/docs",
        "redoc": "/redoc",
    }
