"""Expose the existing standalone assertion suites to pytest discovery."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def test_key_resolution_script():
    result = subprocess.run([sys.executable, str(ROOT / 'test_key_resolution.py')],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'KEY_RESOLUTION_SMOKE PASS' in result.stdout


def test_symbiotic_loop_script():
    result = subprocess.run([sys.executable, str(ROOT / 'test_symbiotic_loop.py')],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'SYMBIOTIC_LOOP PASS' in result.stdout
