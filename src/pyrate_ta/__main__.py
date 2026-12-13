"""Package execution entry point: python -m pyrate_ta launches the GUI via launcher."""

from __future__ import annotations

import sys

from pyrate_ta.launcher import main

if __name__ == "__main__":
    sys.exit(main())
