"""Reading an `.npy` file into RAM past the page cache (ADR 0005 A7, A8).

`read_npy` fills a fresh array from the file with `F_NOCACHE` set on macOS, so the explicit copy
is the only one held: the page cache does not keep a second copy of a preloaded chunk.
"""

import fcntl
import sys
from pathlib import Path

import numpy as np

DARWIN = sys.platform == "darwin"


def read_npy(path: Path) -> np.ndarray:
    """The array of an `.npy` file, read into RAM past the page cache (`F_NOCACHE` on macOS)."""
    with open(path, "rb", buffering=0) as f:
        if DARWIN:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        if dtype.hasobject or (fortran and len(shape) > 1):
            raise ValueError(f"{path}: only plain C-ordered arrays are read")
        out = np.empty(shape, dtype)
        view = memoryview(out.reshape(-1)).cast("B")
        done = 0
        while done < len(view):
            n = f.readinto(view[done:])
            if not n:
                raise ValueError(f"{path}: the file ends before its array does")
            done += n
    return out
