# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Optional component interface.

Reserved for future optional payloads.  The loader exposes stable entry points
that resolve to ``None`` while no payload is installed, so callers can always
import from here without a presence check.

A payload placed in this directory is expected to provide:

* ``resolve_kernel()`` — return a callable, or ``None`` when unavailable
* ``kernel_version()`` — return an integer build identifier, or ``0``

Until then both resolve to their absent-state values and every caller falls
back to its built-in path.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = [
    "payload_available",
    "resolve_kernel",
    "kernel_version",
]


def payload_available() -> bool:
    """Return True when an optional payload is installed.

    Currently always False; kept so callers can query without try/except.
    """
    return False


def resolve_kernel() -> Optional[Callable[..., Any]]:
    """Return the optional kernel entry point, or None when not installed."""
    return None


def kernel_version() -> int:
    """Return the optional kernel build identifier, or 0 when not installed."""
    return 0