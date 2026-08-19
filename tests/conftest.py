"""
conftest.py

pytest loads this before collecting any test in this directory, so every
test module can just `import prepare_data`, `import forecast`, etc.
directly, without repeating a sys.path hack per file. src/ isn't a
package (no __init__.py, by design - the scripts are meant to be run
directly with `python src/whatever.py`), so this is the standard way to
make it importable for tests.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
