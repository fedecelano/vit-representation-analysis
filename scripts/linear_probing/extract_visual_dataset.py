"""Extract and resume full dense SteerViT features for a GQA 5k split.

Recovery boundary = last committed shard. An index JSON is committed LAST,
so a pair is complete only when both index and SafeTensors exist. Re-running
with identical arguments validates committed prefixes and resumes from there.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from safetensors import safe_open
from safetensors.torch import save_file
from steervit import SteerViT

from representation_analysis.data.gqa_dataset import GQAImageDataset
from representation_analysis.extraction.visual_features import ViTFeatureExtractor


GEOMETRY_KEYS = ("original_width", "original_height", "resized_width",
                 "resized_height", "crop_left", "crop_top")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def expected_meta(dataset, args, model):
    # Store a fingerprint of the *actual records*, protecting against changed
    # dataset order, filenames or selected split during resume.
    record_pairs = [(i, str(p)) for i, p in dataset.records]
    records_hash = hashlib.sha256(json.dumps(record_pairs).encode()).hexdigest()
    checkpoint_path = Path(args.checkpoint).expanduser()
    checkpoint_id = ("file_sha256:" + sha256_file(checkpoint_path.resolve())
                     if checkpoint_path.is_file() else "hf:" + args.checkpoint)
    transform = model.get_transforms()
    return {
        "format_version": 2,
        "dataset_dir": str(dataset.root),
        "split": args.split,
        "num_images": len(dataset),
        "records_sha256": records_hash,
        "checkpoint": args.checkpoint,
        "checkpoint_id": checkpoint_id,
        "model_name": model.config["vision_encoder"]["model_name"],
        "image_size": list(model.image_size),
        "patch_size": model.patch_size,
        "num_tokens": model.num_img_tokens,
        "embedding_dim": model.feature_dim,
        "layer_names": ["L0"] + [f"L{i}" for i in range(1, len(model.vision_model.trunk.blocks)+1)] + ["Final"],
        "dtype": "float16",
        "steering": "disabled_texts_none",
        "transform": repr(transform),
        "shard_size": args.shard_size,
        # batch_size/workers may safely change on resume (not output semantics).
    }


def validate_existing(output_dir, expected, dataset):
    config_path = output_dir / "run_config.json"
    if not config_path.is_file():
        if list(output_dir.iterdir()):
            raise RuntimeError("Output directory nonempty without run_config.json; do not overwrite")
        atomic_json(config_path, expected)
        return 0, 0
    stored = json.loads(config_path.read_text(encoding="utf-8"))
    if stored != expected:
        differing = [k for k in set(stored) | set(expected) if stored.get(k) != expected.get(k)]
        raise RuntimeError(f"Resume configuration mismatch in: {sorted(differing)}")
    # A mid-save interruption can leave .tmp files or an unindexed tensor.
    for temp in output_dir.glob("shard_*.tmp*"):
        temp.unlink()
    for tensor in output_dir.glob("shard_*.safetensors"):
        if not tensor.with_suffix(".json").exists():
            print(f"Removing orphan tensor from interrupted shard: {tensor.name}", flush=True)
            tensor.unlink()
    indices = sorted(output_dir.glob("shard_*.json"))
    processed = 0
    for i, idx_path in enumerate(indices):
        if idx_path.name != f"shard_{i:06d}.json":
            raise RuntimeError(f"Missing/out-of-order shard index before {idx_path.name}")
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        tensor_path = output_dir / f"shard_{i:06d}.safetensors"
        if idx.get("shard") != tensor_path.name or not tensor_path.is_file():
            raise RuntimeError(f"Missing/inconsistent shard tensor: {idx_path.name}")
        ids = idx.get("image_ids", [])
        paths = idx.get("image_paths", [])
        n = len(ids)
        if n <= 0 or n > expected["shard_size"]:
            raise RuntimeError(f"Invalid shard count: {idx_path.name}")
        if i < len(indices)-1 and n != expected["shard_size"]:
            raise RuntimeError("Non-final shard has wrong length")
        if processed + n > len(dataset):
            raise RuntimeError("Committed shards exceed dataset size")
        expected_records = dataset.records[processed:processed+n]
        if ids != [x[0] for x in expected_records] or paths != [str(x[1]) for x in expected_records]:
            raise RuntimeError(f"Dataset order mismatch at {idx_path.name}")
        if idx.get("sha256") != sha256_file(tensor_path):
            raise RuntimeError(f"Tensor corrupted or hash mismatch: {tensor_path.name}")
        with safe_open(tensor_path, framework="pt", device="cpu") as sf:
            if set(sf.keys()) != {"visual_features"}:
                raise RuntimeError(f"Unexpected tensor keys: {tensor_path.name}")
            sl = sf.get_slice("visual_features")
            if tuple(sl.get_shape()) != (n, len(expected["layer_names"]), expected["num_tokens"], expected["embedding_dim"]):
                raise RuntimeError(f"Invalid tensor shape: {tensor_path.name}")
        if len(idx.get("geometry", [])) != n:
            raise RuntimeError(f"Geometry metadata missing in {idx_path.name}")
        processed += n
    if processed < len(dataset) and indices and len(json.loads(indices[-1].read_text(encoding="utf-8"))["image_ids"]) != expected["shard_size"]:
        raise RuntimeError("Last committed shard is partial but dataset incomplete")
    return processed, len(indices)


def commit_shard(output_dir, idx, feature_batches, ids, paths, geometry):
    name = f"shard_{idx:06d}"
    tensor_path = output_dir / f"{name}.safetensors"
    index_path = output_dir / f"{name}.json"
    if tensor_path.exists() or index_path.exists():
        raise FileExistsError(name)
    temp_tensor = output_dir / f"{name}.tmp.safetensors"
    tensor = torch.cat(feature_batches, dim=0).contiguous()
    if tensor.shape[0] != len(ids) or len(geometry) != len(ids) or len(paths) != len(ids):
        raise RuntimeError("Shard metadata/feature count mismatch")
    try:
        save_file({"visual_features": tensor}, str(temp_tensor), metadata={"format_version":"2", "layer_order":"L0,L1..LN,Final"})
        # Tensor FIRST. Index and its hash mark the shard as fully committed.
        os.replace(temp_tensor, tensor_path)
        atomic_json(index_path, {
            "shard": tensor_path.name,
            "sha256": sha256_file(tensor_path),
            "image_ids": ids,
            "image_paths": paths,
            "geometry": geometry,
        })
    finally:
        temp_tensor.unlink(missing_ok=True)
    print(f"Committed {name}: {len(ids)} images", flush=True)


@torch.inference_mode()
def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    model = SteerViT.from_pretrained(args.checkpoint, device="cuda:0")
    model_load_seconds = time.perf_counter() - run_started
    print(f"TIMING model_load_s={model_load_seconds:.2f}", flush=True)
    model.eval()
    model.requires_grad_(False)
    # No set_gate_factor(): passing texts=None bypasses gated cross-attention.
    dataset = GQAImageDataset(args.dataset_dir, args.split, model.get_transforms(), limit=args.limit)
    expected = expected_meta(dataset, args, model)
    resume_started = time.perf_counter()
    processed, shard_idx = validate_existing(output_dir, expected, dataset)
    resume_seconds = time.perf_counter() - resume_started
    print(f"TIMING resume_verification_s={resume_seconds:.2f}", flush=True)
    print(f"Resume: {processed}/{len(dataset)} images already committed in {shard_idx} shards", flush=True)
    if processed == len(dataset):
        print("All images already extracted", flush=True)
        return
    loader = DataLoader(Subset(dataset, range(processed, len(dataset))),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    extractor = ViTFeatureExtractor(model)
    extractor.register_hooks()
    feature_batches, ids, paths, geometry = [], [], [], []
    images_new = 0
    batch_count = 0
    data_wait_s = 0.0
    forward_s = 0.0
    cpu_copy_s = 0.0
    shard_write_s = 0.0
    loop_start = time.perf_counter()
    last_step_end = loop_start
    try:
        for batch in loader:
            if args.profile:
                data_wait_s += time.perf_counter() - last_step_end
                step_start = time.perf_counter()
            image = batch["image"].to("cuda:0", non_blocking=True)
            extractor.clear()
            final = model(image, texts=None)
            dense = extractor.get_features()
            if dense.shape != (image.shape[0], len(expected["layer_names"]), expected["num_tokens"], expected["embedding_dim"]):
                raise RuntimeError(f"Unexpected feature shape: {tuple(dense.shape)}")
            torch.testing.assert_close(dense[:, -1], final, rtol=1e-4, atol=1e-5)
            if not torch.isfinite(dense).all():
                raise RuntimeError("Non-finite features")
            if args.profile:
                torch.cuda.synchronize()
                forward_s += time.perf_counter() - step_start
                copy_start = time.perf_counter()
            feature_batches.append(dense.to(device="cpu", dtype=torch.float16))
            if args.profile:
                torch.cuda.synchronize()
                cpu_copy_s += time.perf_counter() - copy_start
            extractor.clear()
            batch_n = len(batch["image_id"])
            ids.extend(batch["image_id"])
            paths.extend(batch["image_path"])
            geometry.extend([{key: int(batch[key][j]) for key in GEOMETRY_KEYS}
                             for j in range(batch_n)])
            images_new += batch_n
            batch_count += 1
            # Batch sizes may change between runs; split buffered data exactly
            # at shard boundaries. This supports partial final batches as well.
            while len(ids) >= args.shard_size:
                combined = torch.cat(feature_batches, 0)
                n = args.shard_size
                write_start = time.perf_counter()
                commit_shard(output_dir, shard_idx, [combined[:n]], ids[:n], paths[:n], geometry[:n])
                shard_write_s += time.perf_counter() - write_start
                feature_batches = [combined[n:]] if combined.shape[0] > n else []
                ids, paths, geometry = ids[n:], paths[n:], geometry[n:]
                processed += n
                shard_idx += 1
            print(f"Extracted {processed + len(ids)}/{len(dataset)} images (committed {processed})", flush=True)
            last_step_end = time.perf_counter()
        if ids:
            write_start = time.perf_counter()
            commit_shard(output_dir, shard_idx, feature_batches, ids, paths, geometry)
            shard_write_s += time.perf_counter() - write_start
            processed += len(ids)
    finally:
        extractor.remove_hooks()
    if processed != len(dataset):
        raise RuntimeError("Incomplete extraction")
    loop_seconds = time.perf_counter() - loop_start
    print(f"Extraction completed: {processed} images", flush=True)
    print(f"TIMING extraction_loop_s={loop_seconds:.2f} new_images={images_new} "
          f"throughput_img_s={images_new / loop_seconds:.3f}", flush=True)
    if args.profile:
        print(f"TIMING profile_batches={batch_count} dataloader_wait_s={data_wait_s:.2f} "
              f"forward_and_checks_s={forward_s:.2f} gpu_to_cpu_s={cpu_copy_s:.2f} "
              f"shard_writes_s={shard_write_s:.2f}", flush=True)
    print(f"TIMING total_script_s={time.perf_counter() - run_started:.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--checkpoint", default="steervit_dinov2_base.pth")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--profile", action="store_true", help="Measure dataloader, GPU forward, CPU transfer and shard writing times")
    p.add_argument("--shard-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="For a separate small test output; cannot resume a full run")
    args = p.parse_args()
    if min(args.batch_size, args.shard_size) <= 0 or args.workers < 0:
        p.error("batch-size/shard-size must be positive and workers >= 0")
    if args.limit is not None and args.limit <= 0:
        p.error("limit must be positive")
    main(args)
