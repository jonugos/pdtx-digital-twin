"""
Database configuration and session management.
Supports SQLite for development and PostgreSQL for production.
"""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base
from typing import Generator
import os
from dotenv import load_dotenv

load_dotenv()

# Default to SQLite for easy development setup
DEFAULT_DB = "sqlite:///./pdtx_platform.db"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB)

# SQLite needs special handling
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=os.getenv("DEBUG", "False").lower() == "true"
    )
else:
    # PostgreSQL with connection pooling
    engine = create_engine(
        DATABASE_URL,
        pool_size=int(os.getenv("DATABASE_POOL_SIZE", "20")),
        max_overflow=10,
        pool_pre_ping=True,
        echo=os.getenv("DEBUG", "False").lower() == "true"
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db() -> Generator:
    """
    Dependency for FastAPI to get database session.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Initialize database tables."""
    from . import models  # Import models to register them
    Base.metadata.create_all(bind=engine)
    _apply_sqlite_compatibility_migrations()


def _apply_sqlite_compatibility_migrations() -> None:
    """
    Apply lightweight SQLite `ALTER TABLE` migrations for legacy local DB files.

    This keeps older dev databases compatible with current ORM models without
    requiring a full Alembic setup for local/demo workflows.
    """
    if not DATABASE_URL.startswith("sqlite"):
        return

    patients_migrations = {
        "language": "ALTER TABLE patients ADD COLUMN language VARCHAR(10) DEFAULT 'en'",
        "language_preference": "ALTER TABLE patients ADD COLUMN language_preference VARCHAR(10) DEFAULT 'nb'",
        "digital_access_level": "ALTER TABLE patients ADD COLUMN digital_access_level VARCHAR(50)",
        "country": "ALTER TABLE patients ADD COLUMN country VARCHAR(3) DEFAULT 'US'",
        "medical_history_json": "ALTER TABLE patients ADD COLUMN medical_history_json JSON",
        "consent_research": "ALTER TABLE patients ADD COLUMN consent_research BOOLEAN DEFAULT 0",
        "consent_data_sharing": "ALTER TABLE patients ADD COLUMN consent_data_sharing BOOLEAN DEFAULT 0",
        "consent_timestamp": "ALTER TABLE patients ADD COLUMN consent_timestamp DATETIME",
    }

    with engine.begin() as conn:
        inspector = inspect(conn)
        if "patients" not in inspector.get_table_names():
            return

        existing_columns = {column["name"] for column in inspector.get_columns("patients")}
        for column_name, statement in patients_migrations.items():
            if column_name in existing_columns:
                continue
            conn.execute(text(statement))
