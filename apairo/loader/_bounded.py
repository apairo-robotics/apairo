"""One bound, per process, on what the loaders keep between two reads.

A root holds as many loaders as it has channels times recordings, so what each
keeps for itself -- an open file, a decoder, a decoded chunk -- is bounded over
all of them: :data:`OPEN` and :data:`WINDOWS` drop what was used least recently.

An owner is anything with two methods, and is referenced weakly:

* ``_release() -> bool`` drops what it keeps (it is read or opened again on the
  next use), or returns False when a thread is using it right now;
* ``_forked()`` forgets it in a forked child, where the parent's files,
  decoders and locks cannot be used.

Nothing here is pickled: a loader sent to a spawned worker starts empty.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections import OrderedDict
from typing import Any


class Bounded:
    """The owners holding something, the least recently used released first."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._reset()

    def _reset(self) -> None:
        self._lock = threading.RLock()
        self._entries: OrderedDict[weakref.ref, int] = OrderedDict()
        self._total = 0
        self._last: tuple[weakref.ref, int] | None = None  # the newest entry

    def use(self, owner: Any, weight: int = 1) -> None:
        """``owner`` holds ``weight`` and was just used; release others if the
        total is above the limit. ``owner`` itself is never released."""
        last = self._last
        if last is not None and last[0]() is owner and last[1] == weight:
            return  # already the newest: the common case of a sequential read
        ref = weakref.ref(owner)
        with self._lock:
            self._last = (ref, weight)
            previous = self._entries.get(ref)
            self._entries[ref] = weight
            self._entries.move_to_end(ref)
            self._total += weight - (previous or 0)
            if self._total <= self.limit:
                return
            for other in list(self._entries)[:-1]:  # oldest first
                victim = other()
                if victim is None or victim._release():
                    self._total -= self._entries.pop(other, 0)
                    if self._total <= self.limit:
                        break


#: Files and video decoders left open (one of weight 1 each).
OPEN = Bounded(32)
#: Bytes of decoded zarr rows.
WINDOWS = Bounded(256 << 20)

_OWNERS: weakref.WeakSet = weakref.WeakSet()


def register(owner: Any) -> None:
    """Have ``owner._forked()`` called in every forked child."""
    _OWNERS.add(owner)


def _after_fork() -> None:
    for owner in list(_OWNERS):
        owner._forked()
    OPEN._reset()
    WINDOWS._reset()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
