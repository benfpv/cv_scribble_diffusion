"""Starts the app, installed or not, with everything it reads and writes in this folder."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cv_scribble_diffusion.app.startup import main

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
