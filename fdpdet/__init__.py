"""FDP-Det and YOLO11n for ten-class FLIR thermal detection."""

from numbers import Integral
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("person", "bike", "car", "motor", "bus", "truck", "light", "hydrant", "sign", "other vehicle")
VARIANTS = {
    "baseline": (),
    "pcd": ("pcd",),
    "hfse": ("hfse",),
    "dgt": ("dgt",),
    "hfse_pcd": ("hfse", "pcd"),
    "dgt_pcd": ("dgt", "pcd"),
    "hfse_dgt": ("hfse", "dgt"),
    "fdp": ("hfse", "dgt", "pcd"),
}
ALIASES = {"yolo11n": "baseline", "fdp-det": "fdp"}
MODELS = (*VARIANTS, *ALIASES)
DEFAULT_DATA = Path("local-data/flir/flir.yaml")
DEFAULT_TEXT = Path("assets/class_text.json")


def modules_for(variant: str):
    if variant not in MODELS:
        raise ValueError(f"Choose a model from {MODELS}.")
    return VARIANTS[ALIASES.get(variant, variant)]


def validate_seed(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected a nonnegative integer seed.")
    return int(value)


def runtime_seed(value: int) -> int:
    """Keep ordinary seeds unchanged and mix larger integers into NumPy's 32-bit range."""
    seed = validate_seed(value)
    if seed < 2**32:
        return seed
    from numpy.random import SeedSequence

    return int(SeedSequence(seed).generate_state(1)[0])
