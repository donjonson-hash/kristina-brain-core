"""Run the local, finite study series from a checkout or an unpacked release."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from kristina_brain.autonomous.study_queue import main

    main(root / "runtime" / "studies")
