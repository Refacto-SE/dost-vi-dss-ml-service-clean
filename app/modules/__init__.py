"""
Application Modules
"""

from app.modules.health import router as health_router
from app.modules.evaluation import router as evaluation_router
from app.modules.feedback import router as feedback_router
from app.modules.retrain import router as retrain_router
from app.modules.accuracy import router as accuracy_router


__all__ = [
    "health_router",
    "evaluation_router",
    "feedback_router",
    "retrain_router",
    "accuracy_router",
]
