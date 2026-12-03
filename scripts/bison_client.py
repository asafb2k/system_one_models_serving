"""Shim: the API client is bison/client.py. `python scripts/bison_client.py --ask ...` runs it."""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:  # a checkout without `pip install -e .`: make the `bison` package importable
    sys.path.insert(0, _ROOT)

import bison.client as _module  # noqa: E402

if __name__ == "__main__":
    sys.exit(_module.main())
sys.modules[__name__] = _module  # `import bison_client` is the real module: setting an attribute here sets it there
