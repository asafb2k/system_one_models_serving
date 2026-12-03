"""Puts the repository root on sys.path, so a script run as `python scripts/<name>.py` can import the `bison`
package without it being installed. Import it before anything from `bison`."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
