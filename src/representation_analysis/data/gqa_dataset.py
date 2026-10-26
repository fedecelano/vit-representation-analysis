"""Deterministic GQA 5k image loading with exact SteerViT resize/crop metadata."""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class GQAImageDataset(Dataset):
    """Load the exported GQA split without altering its ordering or annotations.

    ``transform`` must be the evaluation Compose returned by
    ``SteerViT.get_transforms()`` (Resize, CenterCrop, ToTensor, Normalize).
    The geometry is measured by applying the *actual* Resize transform, not
    by reimplementing torchvision's resizing/rounding.
    """

    def __init__(self, dataset_dir, split, transform, limit=None):
        self.root = Path(dataset_dir).expanduser().resolve()
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")
        self.split = split
        transforms = getattr(transform, "transforms", None)
        if not transforms or len(transforms) < 2:
            raise ValueError("Expected a Compose beginning with Resize, CenterCrop")
        if type(transforms[0]).__name__ != "Resize" or type(transforms[1]).__name__ != "CenterCrop":
            raise ValueError("SteerViT evaluation transform must start with Resize and CenterCrop")
        self.resize = transforms[0]
        self.crop = transforms[1]
        self.after_resize = transforms[1:]
        crop_size = self.crop.size
        self.crop_height, self.crop_width = int(crop_size[0]), int(crop_size[1])
        image_dir = self.root / "images" / split
        annotation_path = self.root / "annotations" / f"{split}_sceneGraphs.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        graphs = json.loads(annotation_path.read_text(encoding="utf-8"))
        if not isinstance(graphs, dict) or not graphs:
            raise ValueError(f"Unexpected/empty scene graphs: {annotation_path}")
        ids_path = self.root / "image_ids" / f"{split}_ids.json"
        if ids_path.is_file():
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if not isinstance(ids, list):
                raise ValueError(f"Image IDs should be a list: {ids_path}")
            image_ids = [str(i) for i in ids]
            if set(image_ids) != set(map(str, graphs)) or len(image_ids) != len(graphs):
                raise ValueError("image_ids file does not match scene graphs")
        else:
            image_ids = sorted((str(i) for i in graphs), key=str)
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            image_ids = image_ids[:limit]
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Duplicate image IDs")
        self.records = []
        for image_id in image_ids:
            path = image_dir / f"{image_id}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
            self.records.append((image_id, path))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_id, path = self.records[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
            original_width, original_height = image.size
            resized = self.resize(image)
            resized_width, resized_height = resized.size
            # CenterCrop in torchvision rounds the half-offset (not floors it).
            crop_left = int(round((resized_width - self.crop_width) / 2.0))
            crop_top = int(round((resized_height - self.crop_height) / 2.0))
            if crop_left < 0 or crop_top < 0:
                raise ValueError("Unexpected center crop padding; inspect preprocessing")
            tensor = resized
            for operation in self.after_resize:
                tensor = operation(tensor)
        if tuple(tensor.shape[-2:]) != (self.crop_height, self.crop_width):
            raise ValueError("Unexpected transformed image size")
        return {
            "image": tensor,
            "image_id": image_id,
            "image_path": str(path),
            "original_width": original_width,
            "original_height": original_height,
            "resized_width": resized_width,
            "resized_height": resized_height,
            "crop_left": crop_left,
            "crop_top": crop_top,
        }
