"""Project-wide tweaks injected before other imports."""

try:
    import numpy as _np

    if not hasattr(_np, "NaN"):
        _np.NaN = _np.nan  # Restore alias removed in numpy>=2.
except Exception:
    # Best-effort shim – Cognee will still run if numpy is unavailable.
    pass
