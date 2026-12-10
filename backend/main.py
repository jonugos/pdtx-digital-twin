"""FastAPI Main Application - API Gateway."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

# Ensure unified scientific core (`src/carepath_twin`) is importable regardless of working directory
_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

# Load environment
load_dotenv()

# Import streamlined v3 + system routers
from routers import system_router, v3_router

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from database.config import init_db as init_database_tables
except Exception:  # pragma: no cover - defensive import fallback
    init_database_tables = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Ensure ORM tables exist for local/dev startup.
    """
    if init_database_tables is None:
        logger.warning("Database initializer unavailable; skipping startup table initialization.")
    else:
        try:
            init_database_tables()
            logger.info("Database tables initialized/verified at startup.")
        except SQLAlchemyError as exc:
            logger.error("Database table initialization failed: %s", exc)
        except Exception as exc:  # pragma: no cover - safety net
            logger.error("Unexpected error during database initialization: %s", exc)

    yield


# Create FastAPI app
app = FastAPI(
    title="CarePath Adaptive Digital Twin API (CE-C3T v3.5)",
    description="Congestion- & Equity-Aware Causal Contextual Digital Twin for NHS Stepped-Care & Multi-Tier Operations.",
    version="3.5.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# CORS middleware
def _resolve_cors_origins() -> list[str]:
    configured = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    origins = [item.strip() for item in configured.split(",") if item.strip()]
    deduped: list[str] = []
    for origin in origins:
        if origin not in deduped:
            deduped.append(origin)
    return deduped


origins = _resolve_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing."""
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    logger.info(
        f"{request.method} {request.url.path} - {response.status_code} - {duration:.3f}s"
    )
    return response


# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    db_status = "unknown"
    try:
        from database import SessionLocal
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {str(e)}"

    return {
        "status": "healthy",
        "version": "3.5.0",
        "timestamp": time.time(),
        "database": db_status
    }

# Mount v3 CE-C3T scientific endpoints + system manifest (with /api/v2/system/manifest alias)
app.include_router(v3_router, prefix="/api/v3")
app.include_router(system_router, prefix="/api/v3", tags=["System"])
app.include_router(system_router, prefix="/api/v2", tags=["System Compat"])


@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "message": "CarePath Adaptive Twin API (CE-C3T v3.5)",
        "version": "3.5.0",
        "docs": "/api/docs",
        "api_prefix": "/api/v3",
        "system_manifest": "/api/v3/system/manifest",
        "access_mode": "open_access_research",
    }

if __name__ == "__main__":
    import uvicorn

    default_port = int(os.getenv("PORT", os.getenv("BACKEND_PORT", "8010")))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=default_port,
        reload=os.getenv("DEBUG", "False").lower() == "true"
    )
