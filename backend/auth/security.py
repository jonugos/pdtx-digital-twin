"""Authentication utilities for the open-access research runtime.

All endpoints are public in the current Paper 2 demo scope. Auth guards return
a guest research user so routers can keep one dependency contract without
pretending JWT authentication is active.
"""

from typing import Optional

from database import models


class _GuestUser:
    """Minimal user-like object for open-access mode."""

    id = "guest"
    email = "guest@carepath.local"
    full_name = "Research Guest"
    role = "research_guest"
    is_active = True


_GUEST = _GuestUser()


def get_current_user() -> models.User:
    """Always return the guest user; no authentication is required."""

    return _GUEST  # type: ignore[return-value]


def get_current_user_optional() -> Optional[models.User]:
    """Return the guest user in open-access mode."""

    return _GUEST  # type: ignore[return-value]


class _NoOpRoleChecker:
    """Role checker that always passes in open-access research mode."""

    def __init__(self, allowed_roles: list[str]):
        self.allowed_roles = allowed_roles

    def __call__(self) -> models.User:
        return _GUEST  # type: ignore[return-value]


# Pre-defined role checkers. These are pass-through in open-access mode.
require_admin = _NoOpRoleChecker(["admin"])
require_clinician = _NoOpRoleChecker(["primary_care", "triage", "specialist", "admin"])
require_triage = _NoOpRoleChecker(["triage", "admin"])
require_specialist = _NoOpRoleChecker(["specialist", "admin"])
require_service_manager = _NoOpRoleChecker(["service_manager", "admin"])
