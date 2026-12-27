"""Run Autonomous from the checkout without installing or upgrading Brain Core."""

import sys
from pathlib import Path


def launch() -> None:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    if len(sys.argv) == 1:
        sys.argv.append("demo")
    from kristina_brain.autonomous.__main__ import main

    main()


if __name__ == "__main__":
    launch()
