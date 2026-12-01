import argparse
import importlib.util
import os
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import torch

from facephys_torch import FacePhysTorch, assign_keras_weights


DEFAULT_OUTPUT = Path("checkpoints") / "facephys_torch" / "facephys_rlap.pt"


def default_open_rppg_weight_path():
    dist = distribution("open-rppg")
    return Path(dist.locate_file("rppg/weights/FacePhys.rlap.weights.h5"))


def load_open_rppg_facephys_class():
    dist = distribution("open-rppg")
    facephys_path = Path(dist.locate_file("rppg/models_code/FacePhys.py"))
    spec = importlib.util.spec_from_file_location("open_rppg_facephys_source", facephys_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FacePhys


def load_keras_arrays(weight_path):
    os.environ.setdefault("KERAS_BACKEND", "jax")
    os.environ["MPLCONFIGDIR"] = os.environ.get("MPLCONFIGDIR", "/private/tmp/mplcache")
    FacePhys = load_open_rppg_facephys_class()

    model = FacePhys([2] * 4, [32] * 4)
    model.build((1, 1, 36, 36, 3))
    model.load_weights(str(weight_path))
    return [np.asarray(weight) for weight in model.weights]


def convert_weights(input_path=None, output_path=DEFAULT_OUTPUT, strict=True):
    input_path = Path(input_path or default_open_rppg_weight_path())
    output_path = Path(output_path)
    arrays = load_keras_arrays(input_path)
    model = FacePhysTorch()
    result = assign_keras_weights(model, arrays, strict=strict)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": "FacePhysTorch",
            "source": str(input_path),
            "state_dict": model.state_dict(),
            "assigned": result.assigned,
            "missing": result.missing,
        },
        output_path,
    )
    return output_path, result


def parse_args():
    parser = argparse.ArgumentParser(description="Convert open-rppg FacePhys .weights.h5 to a PyTorch checkpoint.")
    parser.add_argument("--input", default=None, help="Path to FacePhys.rlap.weights.h5. Defaults to installed open-rppg.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output .pt path.")
    parser.add_argument("--no-strict", action="store_true", help="Skip mismatched weights instead of failing.")
    return parser.parse_args()


def main():
    args = parse_args()
    output, result = convert_weights(args.input, args.output, strict=not args.no_strict)
    print(f"Wrote {output}")
    print(f"Assigned weights: {result.assigned}")
    if result.missing:
        print("Skipped/missing:")
        for item in result.missing:
            print(f"  {item}")


if __name__ == "__main__":
    main()
