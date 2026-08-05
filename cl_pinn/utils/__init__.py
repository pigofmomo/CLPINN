"""Upstream utilities plus CL-PINN experiment serialization."""

from deepxde.utils import *  # noqa: F401,F403
from deepxde.utils import saveplot

from pathlib import Path
import json


def saveconfig(config, path):
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

