"""What a pipeline stage declares, and what it receives when it runs."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from hft.config import Section


@dataclass(frozen=True)
class StageContext:
    """Everything a stage may use. It reads only `inputs` and writes only into `output_dir`."""

    name: str
    config: Mapping[str, Section]
    inputs: Mapping[str, Path]
    output_dir: Path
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
    """

    name: str
    fn: Callable[[StageContext], None]
    config_sections: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    code: tuple[str, ...] = ()
    seeded: bool = False
