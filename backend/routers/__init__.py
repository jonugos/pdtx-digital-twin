"""Router package initialization for CarePath Adaptive Twin v3.5."""
from .system import router as system_router
from .v3 import v3_router

__all__ = [
    "system_router",
    "v3_router",
]
