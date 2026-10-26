"""Layer-wise extraction of dense visual tokens from the SteerViT vision backbone.

Layer order: L0 (after norm_pre), L1..L{num_blocks} (after each ViT
block), Final (after the trunk's final normalization).

The extractor does not change the model's forward computation. Call the model
with ``texts=None`` when extracting visual-only representations.
"""

import torch


class ViTFeatureExtractor:
    """Collect visual tokens at every layer using forward hooks."""

    def __init__(self, model):
        self.model = model
        self.trunk = model.vision_model.trunk
        self.blocks = self.trunk.blocks
        self.features = {}
        self.hooks = []

    @property
    def layer_names(self):
        return (["L0"]
                + [f"L{i}" for i in range(1, len(self.blocks) + 1)]
                + ["Final"])

    def _capture_tensor(self, name):
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"Expected tensor from {name}, got {type(output).__name__}"
                )
            self.features[name] = output.detach()
        return hook

    def _capture_block(self, name):
        def hook(module, inputs, output):
            # SteerViT block_forward returns (visual_tokens, text_feats, attn_mask).
            if not isinstance(output, (tuple, list)) or not output:
                raise TypeError(f"Expected tuple/list from {name}")
            tokens = output[0]
            if not isinstance(tokens, torch.Tensor):
                raise TypeError(f"Expected visual tensor from {name}")
            self.features[name] = tokens.detach()
        return hook

    def register_hooks(self):
        if self.hooks:
            raise RuntimeError("Hooks already registered; remove them first")

        # The trunk calls norm_pre directly before self.blocks. The hook also
        # works when norm_pre is nn.Identity.
        self.hooks.append(
            self.trunk.norm_pre.register_forward_hook(self._capture_tensor("L0"))
        )
        for idx, block in enumerate(self.blocks, start=1):
            self.hooks.append(
                block.register_forward_hook(self._capture_block(f"L{idx}"))
            )
        self.hooks.append(
            self.trunk.norm.register_forward_hook(self._capture_tensor("Final"))
        )

    def clear(self):
        """Clear retained tensors before a new forward pass."""
        self.features.clear()

    def get_features(self):
        """Return [batch, num_blocks+2, tokens, dim], ordered by layer_names."""
        missing = [name for name in self.layer_names if name not in self.features]
        if missing:
            raise RuntimeError(f"Missing layer features: {missing}")
        tensors = [self.features[name] for name in self.layer_names]
        shape = tensors[0].shape
        if any(t.shape != shape for t in tensors):
            raise RuntimeError("Inconsistent visual token shapes across layers")
        return torch.stack(tensors, dim=1)

    def remove_hooks(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        self.clear()
