"""Assemble all eight detectors from a common ten-class YOLO11n initialization."""

from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel, parse_model, yaml_model_load

from fdpdet import CLASSES, modules_for, runtime_seed
from fdpdet.modules import DGT, HFSE, PCD


def _assemble(model, modules, text, seed):
    """Route P4 through HFSE, the top-down path through DGT and the class branch through PCD."""
    if len(model.model) != 24 or model.model[-1].f != [16, 19, 22]:
        raise ValueError("Expected the standard YOLO11n detection graph.")
    has_wave = "hfse" in modules
    guided = "dgt" in modules
    prototype = "pcd" in modules
    # Preserve the graph positions of the P4 output and merge for each configuration.
    wave_slot = has_wave or guided
    tap_slot = guided or prototype
    original = model.yaml["backbone"] + model.yaml["head"]
    graph, layers, positions = [], [], {}
    saved = set()

    def append(layer, spec):
        layer.i, layer.f = len(layers), spec[0]
        layer.type = type(layer).__name__
        layer.np = sum(p.numel() for p in layer.parameters())
        refs = layer.f if isinstance(layer.f, list) else [layer.f]
        saved.update(i for i in refs if i != -1)
        graph.append(spec)
        layers.append(layer)

    def remap(index):
        return -1 if index == -1 else positions[index]

    for index, (layer, spec) in enumerate(zip(model.model, original, strict=True)):
        spec = deepcopy(spec)
        source = spec[0]
        spec[0] = [remap(i) for i in source] if isinstance(source, list) else remap(source)
        if index == 14 and guided:
            torch.default_generator.manual_seed(seed)
            layer = DGT()
            spec = [[positions[13], positions[4]], 1, "DGT", [128, 128, 16, 3]]
        elif index == 23 and prototype:
            torch.default_generator.manual_seed(seed)
            layer = PCD(layer, text)
            spec = [spec[0], 1, "PCD", ["nc", 64, 0.1]]
        append(layer, spec)
        if index == 6 and wave_slot:
            if has_wave:
                # Initialize HFSE at the same point in the backbone as in a direct build.
                torch.default_generator.manual_seed(seed)
                prefix = deepcopy(model.yaml)
                prefix.update(backbone=prefix["backbone"][:7], head=[])
                parse_model(prefix, ch=3, verbose=False)
                append(HFSE(), [-1, 1, "HFSE", [128, 2, 5]])
            else:
                append(nn.Identity(), [-1, 1, "nn.Identity", []])
        if index == 13 and tap_slot:
            append(nn.Identity(), [-1, 1, "nn.Identity", []])
        positions[index] = len(layers) - 1

    model.model = nn.Sequential(*layers)
    model.save = sorted(saved)
    boundary = len(model.yaml["backbone"]) + int(wave_slot)
    model.yaml.update(backbone=graph[:boundary], head=graph[boundary:])


def build_model(variant: str, seed: int, *, weights=None, text=None) -> DetectionModel:
    """Initialize every shared parameter before adding the selected modules."""
    modules = modules_for(variant)
    seed = runtime_seed(seed)
    if "pcd" in modules and text is None:
        raise ValueError("PCD requires class vectors from build_text.py.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        config = yaml_model_load("yolo11n.yaml")
        config["nc"] = len(CLASSES)
        model = DetectionModel(config, ch=3, verbose=False)
        if weights is not None:
            model.load(weights, verbose=True)
        if modules:
            _assemble(model, modules, text, seed)
        model.yaml["yaml_file"] = variant
        model.names = dict(enumerate(CLASSES))
        model.task = "detect"
        return model
