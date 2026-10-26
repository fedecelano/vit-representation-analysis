import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main(output_dir):
    output_dir = Path(output_dir)
    config_path = output_dir / "run_config.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    config = json.loads(config_path.read_text())

    indices = sorted(output_dir.glob("shard_*.json"))

    if not indices:
        raise RuntimeError("No shard indices found")

    all_ids = []
    total_images = 0

    for index_path in indices:
        index = json.loads(index_path.read_text())

        tensor_path = output_dir / index["shard"]
        tensors = load_file(str(tensor_path), device="cpu")

        features = tensors["visual_features"]
        final_cls = tensors["final_cls"]

        image_ids = index["image_ids"]
        image_paths = index["image_paths"]

        assert features.ndim == 4
        assert features.shape[1:] == (12, 577, 768)
        assert final_cls.shape[1:] == (768,)

        assert features.shape[0] == len(image_ids)
        assert final_cls.shape[0] == len(image_ids)
        assert len(image_ids) == len(image_paths)

        assert features.dtype == torch.float16
        assert final_cls.dtype == torch.float16

        assert torch.isfinite(features).all()
        assert torch.isfinite(final_cls).all()

        all_ids.extend(image_ids)
        total_images += len(image_ids)

        print(
            tensor_path.name,
            "features:", tuple(features.shape),
            "CLS:", tuple(final_cls.shape),
        )

    assert total_images == config["num_images"]
    assert len(all_ids) == len(set(all_ids))

    print("Total images:", total_images)
    print("All shapes and IDs validated!")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    main(args.output_dir)
