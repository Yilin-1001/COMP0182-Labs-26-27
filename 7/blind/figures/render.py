"""Redraw every flowchart in this folder (each level*/name/name.py writes name.png and name.pdf).

    python3 blind/figures/render.py            # all levels
    python3 blind/figures/render.py level2     # folders whose name starts with level2

Needs only matplotlib. The shared drawing code is flowchart.py.
"""

from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    prefixes = sys.argv[1:] or ["level"]
    folders = sorted(d for d in HERE.iterdir() if d.is_dir() and d.name.startswith(tuple(prefixes)))
    scripts = sorted(p for folder in folders for p in folder.glob("*/*.py"))
    if not scripts:
        sys.exit(f"No diagram scripts under {', '.join(prefixes)}")
    for script in scripts:
        subprocess.run([sys.executable, str(script)], check=True, cwd=HERE)


if __name__ == "__main__":
    main()
