"""Which files are a channel's own, and whether its output is finished.

One definition for everything that deletes or replaces a channel's data --
:func:`~apairo.core.config.remove_channel` and a recomputed
``run_preprocess`` output: a file another channel reads, or that is reached
through a symbolic link, is not the channel's to delete.
"""

from __future__ import annotations

import os
from pathlib import Path

# In the directory of a preprocess output from before its first change until its
# channel is registered. It holds the host and pid of the run.
IN_PROGRESS = ".apairo-incomplete"


def is_incomplete(directory: str | Path) -> bool:
    """Does *directory* hold the output of a run that has not finished?"""
    return os.path.lexists(os.path.join(directory, IN_PROGRESS))


def incomplete_message(directory: str | Path) -> str:
    return (
        f"'{directory}' holds the unfinished output of a preprocess run, still "
        f"going or interrupted. If it was interrupted, run the preprocess again "
        f"(it replaces what is there), or delete the directory."
    )


def channels_sharing(channels: dict, channel: str, sequence_dir: Path) -> list[str]:
    """The other channels whose data deleting *channel*'s would delete.

    A channel in the directory of its own name loses that directory whole: with
    it go the suffixed and colocated sub-channels stored there, a channel nested
    under it, and one linked to it. A channel stored elsewhere loses its
    ``array_file`` only, which another channel may read too (two arrays of one
    HDF5 file). A suffixed sub-channel's files are its own."""
    own = channels.get(channel)
    own = own if isinstance(own, dict) else {}
    if own.get("suffix"):
        return []

    def storage(name: str, meta: dict) -> Path:
        return (sequence_dir / str(meta.get("directory") or name)).resolve()

    mine = storage(channel, own)
    whole = str(own.get("directory") or channel) == channel
    sharing = []
    for name, meta in channels.items():
        if name == channel or not isinstance(meta, dict):
            continue
        theirs = storage(name, meta)
        if whole:
            shares = theirs == mine or mine in theirs.parents
        else:
            array_file = own.get("array_file")
            shares = (
                theirs == mine
                and bool(array_file)
                and meta.get("array_file") == array_file
            )
        if shares:
            sharing.append(name)
    return sorted(sharing)
