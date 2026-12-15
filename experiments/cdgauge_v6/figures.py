"""Recreate both sets of figures from the same archived evidence."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    # Separate processes keep the two Matplotlib style configurations independent.
    for layout in ("camera", "preprint"):
        script = Path(__file__).with_name(f"plot_{layout}.py")
        subprocess.run([sys.executable, str(script)], check=True)
