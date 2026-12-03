"""Shim: the playground is served by bison.server (the old standard-library server is gone). `python scripts/bison_ui.py` starts it, as `python scripts/bison_server.py` does."""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:  # a checkout without `pip install -e .`: make the `bison` package importable
    sys.path.insert(0, _ROOT)

import bison.server.app as _module  # noqa: E402

if __name__ == "__main__":
    sys.exit(_module.main())
sys.modules[__name__] = _module  # `import bison_ui` is the real module: setting an attribute here sets it there
