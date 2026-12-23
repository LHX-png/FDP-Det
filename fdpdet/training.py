"""FLIR training with one detection objective for both model architectures."""

from ultralytics.models.yolo.detect import DetectionTrainer

from ultralytics.utils import YAML

from fdpdet import CLASSES, runtime_seed
from fdpdet.model import build_model
from fdpdet.modules import PCD


def separate_text_parameters(optimizer, head: PCD):
    """Exempt the five text-branch tensors from SGD weight decay."""
    wanted = {id(p) for p in head.text_parameters()}
    groups = [g for g in optimizer.param_groups if any(id(p) in wanted for p in g["params"])]
    if len(groups) != 1:
        raise RuntimeError("Unexpected optimizer layout for PCD.")
    group = groups[0]
    text = [p for p in group["params"] if id(p) in wanted]
    if len(text) != len(wanted):
        raise RuntimeError("Incomplete parameter group for PCD.")
    group["params"] = [p for p in group["params"] if id(p) not in wanted]
    optimizer.add_param_group({**group, "params": text, "weight_decay": 0.0})


class FLIRTrainer(DetectionTrainer):
    def __init__(self, variant, text, overrides):
        self.variant = variant
        self.text = text
        requested = overrides["seed"]
        effective = runtime_seed(requested)
        super().__init__(overrides={**overrides, "seed": effective})
        if requested != effective:
            # Preserve the requested integer in run metadata and checkpoints.
            self.args.seed = requested
            YAML.save(self.save_dir / "args.yaml", vars(self.args))

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.data["names"] != dict(enumerate(CLASSES)) or self.data["channels"] != 3:
            raise ValueError("Expected three-channel input and the FLIR class order from prepare_data.py.")
        if weights is None:
            raise ValueError("Training requires the YOLO11n COCO initialization.")
        return build_model(self.variant, self.args.seed, weights=weights, text=self.text)

    def build_optimizer(self, model, **kwargs):
        optimizer = super().build_optimizer(model, **kwargs)
        if isinstance(model.model[-1], PCD):
            separate_text_parameters(optimizer, model.model[-1])
        return optimizer
