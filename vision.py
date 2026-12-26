"""Entry point for an explicitly started local camera. No changes to the service."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from kristina_brain.autonomous.vision_cli import main

    main(root / "runtime" / "vision.db")
