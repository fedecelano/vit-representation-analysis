"""Numerically validate layer-wise visual-token hooks for SteerViT."""

import argparse

import torch
from PIL import Image
from steervit import SteerViT

from representation_analysis.extraction.visual_features import ViTFeatureExtractor


@torch.inference_mode()
def main(checkpoint, image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SteerViT.from_pretrained(checkpoint, device=device)
    model.eval()
    model.requires_grad_(False)
    # texts=None bypasses gated cross-attention in SteerViT's block_forward.

    transform = model.get_transforms()
    with Image.open(image_path) as source:
        image = transform(source.convert("RGB")).unsqueeze(0).to(device)

    trunk = model.vision_model.trunk
    num_blocks = len(trunk.blocks)
    expected_tokens = (
        (model.image_size[0] // model.patch_size)
        * (model.image_size[1] // model.patch_size)
        + trunk.num_prefix_tokens
    )
    expected_shape = (1, num_blocks + 2, expected_tokens, model.feature_dim)

    extractor = ViTFeatureExtractor(model)
    extractor.register_hooks()
    try:
        extractor.clear()
        final_output = model(image, texts=None)
        layers = extractor.get_features()

        print("Layers:", extractor.layer_names)
        print("All layer features:", tuple(layers.shape))
        print("Final model output:", tuple(final_output.shape))
        assert tuple(layers.shape) == expected_shape, (
            f"Expected {expected_shape}, got {tuple(layers.shape)}"
        )
        assert torch.isfinite(layers).all(), "Non-finite layer features"
        assert torch.isfinite(final_output).all(), "Non-finite final output"

        # L0 is the exact output of the pre-block norm_pre hook.
        l0 = extractor.features["L0"]
        torch.testing.assert_close(layers[:, 0], l0, rtol=0, atol=0)

        # The final normalization should reproduce the model output.
        last_block = layers[:, -2]
        normalized_last = trunk.norm(last_block)
        torch.testing.assert_close(
            normalized_last, final_output, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            layers[:, -1], final_output, rtol=0, atol=0
        )
        print("Max difference (norm(L12), final):",
              (normalized_last - final_output).abs().max().item())
        print("Layer extraction validation passed!")
    finally:
        extractor.remove_hooks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    main(args.checkpoint, args.image)
