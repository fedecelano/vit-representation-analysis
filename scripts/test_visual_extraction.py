
import argparse

import torch
from PIL import Image

from steervit import SteerViT
from representation_analysis.extraction.visual_features import (
    ViTFeatureExtractor,
)


@torch.inference_mode()
def main(checkpoint, image_path):

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    # Load model
    model = SteerViT.from_pretrained(
        checkpoint,
        device=device
    )

    model.eval()

    # Disable text conditioning
    model.set_gate_factor(0.0)

    print("Number of blocks:",
          len(model.vision_model.trunk.blocks))
    print("Embedding dimension:", model.feature_dim)
    print("Patch size:", model.patch_size)
    print("Image size:", model.image_size)

    # Prepare image
    transform = model.get_transforms()

    image = Image.open(image_path).convert("RGB")

    image_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    # Register hooks
    extractor = ViTFeatureExtractor(model)
    extractor.register_hooks()

    try:
        extractor.clear()

        # Forward pass
        final_features = model(
            image_tensor,
            texts=None
        )

        # Intermediate features
        layer_features = extractor.get_features()

        print("\n=== FEATURE SHAPES ===")
        print("All layers:", layer_features.shape)
        print("Final output:", final_features.shape)

        # Verify final normalization
        last_block_features = layer_features[:, -1]

        normalized_last_block = (
            model.vision_model.trunk.norm(
                last_block_features
            )
        )

        max_diff = (
            normalized_last_block - final_features
        ).abs().max().item()

        print("\n=== VALIDATION ===")
        print("Max difference:", max_diff)

        torch.testing.assert_close(
            normalized_last_block,
            final_features,
            rtol=1e-4,
            atol=1e-5
        )

        print("Validation passed!")

    finally:
        extractor.remove_hooks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--image",
        required=True
    )

    args = parser.parse_args()

    main(args.checkpoint, args.image)
