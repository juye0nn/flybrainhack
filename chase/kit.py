"""Find the Neuraffica flybrain starter kit (circuit packs + connectome models).

We do not copy the kit (noncommercial license). We look for it, in order:
  1. already installed (``uv sync`` / ``pip install -e`` of the kit),
  2. $FLYBRAIN_KIT (path to a clone of https://github.com/Neuraffica/flybrain),
  3. <repo>/starter-kit, <repo>/../flybrain, <repo>/flybrain
"""
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent


def _candidates():
    env = os.environ.get("FLYBRAIN_KIT")
    if env:
        yield Path(env)
    for p in (_REPO / "starter-kit", _REPO.parent / "flybrain", _REPO / "flybrain",
              _REPO.parent / "starter"):
        yield p


def setup():
    try:
        import flybrain_models  # noqa: F401
        import flybrain_data  # noqa: F401
        return
    except ImportError:
        pass
    for root in _candidates():
        d = root / "packages" / "flybrain-data" / "src"
        m = root / "packages" / "flybrain-models" / "src"
        e = root / "packages" / "flybrain-edge" / "src"
        if d.is_dir() and m.is_dir():
            sys.path[:0] = [str(d), str(m)] + ([str(e)] if e.is_dir() else [])
            return
    raise SystemExit(
        "Cannot find the flybrain starter kit.\n"
        "  git clone https://github.com/Neuraffica/flybrain starter-kit   (inside flybrainhack/)\n"
        "or set FLYBRAIN_KIT=/path/to/flybrain")


setup()
