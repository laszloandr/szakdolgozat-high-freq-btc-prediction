"""What a pipeline stage declares, and what it receives when it runs."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from hft.sections.base import Section


@dataclass(frozen=True)
class StageContext:
    """Everything a stage may use. It reads only `inputs` (and, if it declares `data_key`, the
    immutable input store under `data_root`) and writes only into `output_dir`."""

    name: str
    config: Mapping[str, Section]
    inputs: Mapping[str, Path]
    output_dir: Path
    data_root: Path
    device: torch.device
    seed: int
    log: logging.Logger


@dataclass(frozen=True)
class Stage:
    """One unit of work.

    - `config_sections`: the config sections that affect the result (part of the cache key; the
      stage sees only these).
    - `inputs`: names of earlier stages whose outputs it reads.
    - `code`: modules or packages whose source is part of the cache key. Defaults to the module
      that defines `fn`; declare every package the stage's logic lives in.
    - `seeded`: the result depends on the run seed, which then becomes part of the cache key.
    - `data_key`: for a stage that reads the immutable input store: a JSON-compatible identity of
      the input it will read (for example each day's raw sha256), computed from the config before
      the run starts. It is part of the cache key, so changed input data invalidates the output.
    """

    name: str
    fn: Callable[[StageContext], None]
    config_sections: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    code: tuple[str, ...] = ()
    seeded: bool = False
    data_key: Callable[[Any], Any] | None = None
