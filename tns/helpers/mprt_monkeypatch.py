"""Monkey-patch multiprocessing.resource_tracker so SharedMemory won't be tracked."""

from __future__ import annotations

from multiprocessing import resource_tracker


def remove_shm_from_resource_tracker() -> None:
    """Monkey-patch multiprocessing.resource_tracker so SharedMemory won't be tracked.

    More details at: https://bugs.python.org/issue38119
    """
    if getattr(resource_tracker.register, "__name__", "") == "fix_register":
        return

    # pylint: disable=protected-access
    tracker = getattr(resource_tracker, "_resource_tracker", None)
    orig_register = (
        tracker.register
        if tracker is not None and hasattr(tracker, "register")
        else resource_tracker.register
    )
    orig_unregister = (
        tracker.unregister
        if tracker is not None and hasattr(tracker, "unregister")
        else resource_tracker.unregister
    )

    def fix_register(name: str, rtype: str) -> None:
        if rtype == "shared_memory":
            return
        orig_register(name, rtype)

    def fix_unregister(name: str, rtype: str) -> None:
        if rtype == "shared_memory":
            return
        orig_unregister(name, rtype)

    resource_tracker.register = fix_register
    resource_tracker.unregister = fix_unregister

    cleanup_funcs = getattr(resource_tracker, "_CLEANUP_FUNCS", None)
    if isinstance(cleanup_funcs, dict):
        cleanup_funcs.pop("shared_memory", None)
