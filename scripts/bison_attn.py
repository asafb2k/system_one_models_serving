"""Shim: the Triton attention kernels are bison/attn.py."""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:  # a checkout without `pip install -e .`: make the `bison` package importable
    sys.path.insert(0, _ROOT)

import bison.attn as _module  # noqa: E402

sys.modules[__name__] = _module  # `import bison_attn` is the real module: setting an attribute here sets it there
