"""Shim: the engine is bison/engine.py. `import bison_engine` (scripts/ on the path) still works."""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:  # a checkout without `pip install -e .`: make the `bison` package importable
    sys.path.insert(0, _ROOT)

import bison.engine as _module  # noqa: E402

sys.modules[__name__] = _module  # `import bison_engine` is the real module: setting an attribute here sets it there
