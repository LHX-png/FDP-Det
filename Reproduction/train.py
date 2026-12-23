"""Run the shared FLIR training CLI from the response-letter path."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import main


if __name__ == "__main__":
    main()
