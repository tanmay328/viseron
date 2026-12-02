"""Multiprocessing context used for long-running child processes.

On POSIX, children are created with the ``forkserver`` start method instead of
``fork``. ``forkserver.ensure_running()`` fork+execs a fresh interpreter, so the
snapshot children fork from is clean no matter how much memory the main process is
using or when the child is created. On Windows, ``spawn`` is used because
``forkserver`` is unavailable.

Note that multiprocessing primitives are context-bound: a Queue or Event created in
one context cannot be passed to a child from another context. Anything shared with a
child must be created from the context returned here.
"""

from __future__ import annotations

import multiprocessing as mp
import sys

CHILD_PROCESS_START_METHOD: str = (
    "spawn" if sys.platform == "win32" else "forkserver"
)

_PRELOAD_SET = False


def get_child_process_context() -> mp.context.BaseContext:
    """Return the multiprocessing context for long-running child processes."""
    global _PRELOAD_SET  # noqa: PLW0603  # pylint: disable=global-statement

    context = mp.get_context(CHILD_PROCESS_START_METHOD)
    if CHILD_PROCESS_START_METHOD == "forkserver" and not _PRELOAD_SET:
        set_preload = getattr(context, "set_forkserver_preload", None)
        if callable(set_preload):
            set_preload(["tns.helpers.child_process_preload"])
        _PRELOAD_SET = True
    return context
