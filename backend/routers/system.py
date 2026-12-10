"""
System metadata router.

Exposes a stable, paper-friendly manifest describing the current backend
runtime, workflow shape, and explainability surfaces.
"""
from fastapi import APIRouter

from services.system_manifest import build_system_manifest

router = APIRouter()


@router.get("/system/manifest")
async def get_system_manifest() -> dict[str, object]:
    """
    Return a self-description of the active backend build.

    This endpoint is intentionally read-only and open so docs, demos, and the
    frontend can reference one stable view of the current runtime contract.
    """
    return build_system_manifest()
