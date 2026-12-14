"""Make the agent package (calling-runtime/runtime) and the harness importable from the tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calling-runtime"))
sys.path.insert(0, str(ROOT))
