from fastapi import APIRouter

from routers.v3.causal_learning import router as causal_learning_router
from routers.v3.control_mobo import router as control_mobo_router
from routers.v3.governance import router as governance_router
from routers.v3.simulation import router as simulation_router
from routers.v3.twin_sync import router as twin_sync_router

v3_router = APIRouter()
v3_router.include_router(twin_sync_router)
v3_router.include_router(simulation_router)
v3_router.include_router(causal_learning_router)
v3_router.include_router(control_mobo_router)
v3_router.include_router(governance_router)

__all__ = ["v3_router"]
