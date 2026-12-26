"""Run local profile memory from a checkout without installing Brain Core."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from kristina_brain.autonomous.people_cli import main

    main(root)
