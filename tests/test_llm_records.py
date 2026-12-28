import subprocess
import sys
from pathlib import Path


def test_the_llm_search_records_are_intact_and_consistent():
    script = Path(__file__).resolve().parents[1] / "records" / "llm_search" / "verify.py"
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "LLM-MRG is S2g6o3" in out.stdout
