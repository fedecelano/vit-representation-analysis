"""Validate resumable GQA dense feature shards, without loading all tensors."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(output_dir, verify_values=False):
    root = Path(output_dir)
    config = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    indices = sorted(root.glob("shard_*.json"))
    if not indices:
        raise RuntimeError("No committed shards found")
    all_ids = []
    for i, index_path in enumerate(indices):
        assert index_path.name == f"shard_{i:06d}.json", index_path
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        tensor_path = root / idx["shard"]
        assert tensor_path.name == f"shard_{i:06d}.safetensors" and tensor_path.is_file()
        assert sha256_file(tensor_path) == idx["sha256"], tensor_path
        ids = idx["image_ids"]
        n = len(ids)
        assert n == len(idx["image_paths"]) == len(idx["geometry"])
        assert n > 0
        if i < len(indices)-1:
            assert n == config["shard_size"]
        with safe_open(tensor_path, framework="pt", device="cpu") as f:
            assert list(f.keys()) == ["visual_features"]
            feature = f.get_slice("visual_features")
            assert tuple(feature.get_shape()) == (n, len(config["layer_names"]), config["num_tokens"], config["embedding_dim"])
            if verify_values:
                assert torch.isfinite(f.get_tensor("visual_features")).all(), tensor_path
        for geo in idx["geometry"]:
            for key in ("original_width", "original_height", "resized_width", "resized_height", "crop_left", "crop_top"):
                assert isinstance(geo[key], int)
            assert geo["original_width"] > 0 and geo["original_height"] > 0
            assert geo["resized_width"] >= config["image_size"][1]
            assert geo["resized_height"] >= config["image_size"][0]
        all_ids.extend(ids)
        print(f"Validated {tensor_path.name}: {n} images", flush=True)
    assert len(set(all_ids)) == len(all_ids), "Duplicate IDs"
    assert len(all_ids) <= config["num_images"]
    print(f"Validated {len(all_ids)}/{config['num_images']} images", flush=True)
    if len(all_ids) != config["num_images"]:
        raise RuntimeError("Extraction incomplete (resume job before final validation)")
    print("Validation passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verify-values", action="store_true", help="Load shards and test all values are finite")
    options = parser.parse_args()
    main(options.output_dir, options.verify_values)
