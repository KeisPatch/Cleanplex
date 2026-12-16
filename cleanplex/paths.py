"""Where Cleanplex keeps its files: one data folder, CLEANPLEX_DATA or else ~/.cleanplex.

Everything that must outlive the process (database, thumbnails, hover previews, feedback frames,
models, caches) goes under DATA_DIR. Never build a path from Path.home(): in the Docker image HOME
is /tmp, so files there vanish every time the container is recreated (thumbnails were lost that way).
"""

from __future__ import annotations

import os
from pathlib import Path



def data_dir() -> Path:
    """The data folder as the environment says now (for code that looks it up per call)."""
    return Path(os.environ.get("CLEANPLEX_DATA", Path.home() / ".cleanplex"))


# Fixed at import, for module-level folder constants (tests patch those constants).
DATA_DIR: Path = data_dir()
