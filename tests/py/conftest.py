"""V2 pytest bootstrap. Engine root = workers/py/engine (enables `import src.*` and bare `import align_v2.*`)."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENGINE = _REPO_ROOT / "workers" / "py" / "engine"
_SRC = _ENGINE / "src"
_WORKERS = _REPO_ROOT / "workers" / "py"

for _p in (str(_WORKERS), str(_ENGINE), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
