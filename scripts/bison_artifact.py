"""Shim: the artifact manager is bison/artifact.py. `python scripts/bison_artifact.py ensure`."""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:  # a checkout without `pip install -e .`: make the `bison` package importable
    sys.path.insert(0, _ROOT)

import bison.artifact as _module  # noqa: E402

if __name__ == "__main__":
    sys.exit(_module.main())
sys.modules[__name__] = _module  # `import bison_artifact` is the real module: setting an attribute here sets it there
