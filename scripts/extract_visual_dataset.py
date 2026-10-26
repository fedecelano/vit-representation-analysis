"""
    - Legge il manifest.
    - Carica SteerViT una sola volta.
    - Disattiva lo steering e congela i parametri.
    - Utilizza un DataLoader per caricare le immagini in batch.
    - Recupera le rappresentazioni dei 12 blocchi.
    - Scrive shard SafeTensors e indici JSON.
    - Registra la configurazione dell'esperimento.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file
from steervit import SteerViT

from representation_analysis.extraction.visual_features import (
    ViTFeatureExtractor,
)


class ImageManifestDataset(Dataset):
    def __init__(self, manifest_path, transform):
        self.transform = transform
        self.records = []

        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    self.records.append(record)

        ids = [str(r["image_id"]) for r in self.records]

        if not ids:
            raise ValueError("Empty manifest")

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate image IDs in manifest")

        for record in self.records:
            if not Path(record["image_path"]).is_file():
                raise FileNotFoundError(record["image_path"])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["image_path"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)

        return {
            "image": tensor,
            "image_id": str(record["image_id"]),
            "image_path": record["image_path"],
        }


def write_shard(output_dir, shard_idx, features,
                final_cls, image_ids, image_paths):

    name = f"shard_{shard_idx:06d}"
    tensor_path = output_dir / f"{name}.safetensors"
    index_path = output_dir / f"{name}.json"

    if tensor_path.exists() or index_path.exists():
        raise FileExistsError(f"Shard already exists: {name}")

    tensors = {
        "visual_features": torch.cat(features).contiguous(),
        "final_cls": torch.cat(final_cls).contiguous(),
    }

    # Check the mapping before saving
    assert tensors["visual_features"].shape[0] == len(image_ids)
    assert tensors["final_cls"].shape[0] == len(image_ids)
    assert len(image_ids) == len(image_paths)

    temp_tensor = output_dir / f"{name}.tmp.safetensors"
    temp_index = output_dir / f"{name}.tmp.json"

    metadata = {
        "format_version": "1",
        "feature_type": "raw_block_outputs",
        "storage_dtype": "float16",
    }

    try:
        save_file(tensors, str(temp_tensor), metadata=metadata)

        index = {
            "shard": tensor_path.name,
            "image_ids": image_ids,
            "image_paths": image_paths,
            "tensor_keys": ["visual_features", "final_cls"],
        }

        with open(temp_index, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

        temp_tensor.rename(tensor_path)
        temp_index.rename(index_path)
    finally:
        temp_tensor.unlink(missing_ok=True)
        temp_index.unlink(missing_ok=True)

    print(f"Saved {tensor_path.name}: {len(image_ids)} images",
          flush=True)


@torch.inference_mode()
def main(args):
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()):
        raise RuntimeError(
            "Output directory must be empty. "
            "Use a new directory for each extraction run."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run")

    device = torch.device("cuda:0")

    model = SteerViT.from_pretrained(
        args.checkpoint,
        device=device,
    )
    model.eval()
    model.requires_grad_(False)
    model.set_gate_factor(0.0)

    dataset = ImageManifestDataset(
        args.manifest,
        model.get_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    config = {
        "checkpoint": args.checkpoint,
        "manifest": str(Path(args.manifest).resolve()),
        "num_images": len(dataset),
        "batch_size": args.batch_size,
        "shard_size": args.shard_size,
        "dtype": "float16",
        "num_layers": len(model.vision_model.trunk.blocks),
        "image_size": list(model.image_size),
        "patch_size": model.patch_size,
        "steering": "disabled",
        "texts": None,
        "feature_type": "raw_block_outputs",
        "pooling": "none",
    }

    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    extractor = ViTFeatureExtractor(model)
    extractor.register_hooks()

    feature_buffer = []
    cls_buffer = []
    ids_buffer = []
    paths_buffer = []

    shard_idx = 0
    processed = 0

    try:
        for batch in loader:
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            extractor.clear()

            final_output = model(
                images,
                texts=None,
            )

            layer_features = extractor.get_features()

            # Expected: [B, 12, 577, 768]
            if layer_features.ndim != 4:
                raise RuntimeError(
                    f"Unexpected shape: {layer_features.shape}"
                )

            if layer_features.shape[1:] != (12, 577, 768):
                raise RuntimeError(
                    f"Unexpected feature shape: {layer_features.shape}"
                )

            # Keep inference in float32; convert only for storage
            feature_buffer.append(
                layer_features.detach().to(
                    device="cpu", dtype=torch.float16
                )
            )

            cls_buffer.append(
                final_output[:, 0].detach().to(
                    device="cpu", dtype=torch.float16
                )
            )

            ids_buffer.extend(batch["image_id"])
            paths_buffer.extend(batch["image_path"])

            processed += len(batch["image_id"])

            # Flush whenever the target size is reached
            if len(ids_buffer) >= args.shard_size:
                write_shard(
                    output_dir,
                    shard_idx,
                    feature_buffer,
                    cls_buffer,
                    ids_buffer,
                    paths_buffer,
                )

                shard_idx += 1
                feature_buffer.clear()
                cls_buffer.clear()
                ids_buffer.clear()
                paths_buffer.clear()

            print(
                f"Processed {processed}/{len(dataset)}",
                flush=True,
            )

        if ids_buffer:
            write_shard(
                output_dir,
                shard_idx,
                feature_buffer,
                cls_buffer,
                ids_buffer,
                paths_buffer,
            )

    finally:
        extractor.remove_hooks()

    print("Extraction completed successfully!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--checkpoint",
        default="steervit_dinov2_base.pth",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2
    )
    parser.add_argument(
        "--shard-size", type=int, default=16
    )
    parser.add_argument(
        "--workers", type=int, default=2
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.shard_size < 1:
        parser.error("Batch size and shard size must be positive")

    if args.shard_size % args.batch_size != 0:
        parser.error(
            "Shard size must be a multiple of batch size"
        )

    main(args)
