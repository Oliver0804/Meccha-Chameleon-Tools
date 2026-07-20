"""Runtime platform helpers (Wine detection, DPI awareness, ...)."""
import ctypes


def is_running_under_wine() -> bool:
    """Return True if the current process is running inside Wine.

    Detected by looking for the `wine_get_version` export in ntdll, which
    Wine provides but the real Windows loader does not.
    """
    try:
        ntdll = ctypes.WinDLL("ntdll")
        return hasattr(ntdll, "wine_get_version")
    except Exception:
        return False


def set_dpi_aware() -> str:
    """Best-effort DPI awareness with graceful fallback.

    Returns the strategy that succeeded, or "none" if every path failed.
    """
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
        return "per_monitor_v2"
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "system"
    except Exception:
        pass
    return "none"
