
import torch


class ViTFeatureExtractor:
    """
    Extract intermediate visual representations
    from all Transformer blocks of SteerViT.
    """

    def __init__(self, model):
        self.model = model
        self.blocks = model.vision_model.trunk.blocks

        self.features = {}
        self.hooks = []

    def _hook_fn(self, layer_idx):

        def hook(module, inputs, output):

            # SteerViT blocks return:
            # (visual_features, text_features, attn_mask)
            visual_features = output[0]

            self.features[layer_idx] = (
                visual_features.detach()
            )

        return hook

    def register_hooks(self):

        for idx, block in enumerate(
            self.blocks, start=1
        ):
            handle = block.register_forward_hook(
                self._hook_fn(idx)
            )

            self.hooks.append(handle)

    def clear(self):
        self.features.clear()

    def get_features(self):

        num_layers = len(self.blocks)

        if len(self.features) != num_layers:
            raise RuntimeError(
                f"Expected {num_layers} layers, "
                f"got {len(self.features)}"
            )

        features = [
            self.features[idx]
            for idx in range(1, num_layers + 1)
        ]

        return torch.stack(features, dim=1)

    def remove_hooks(self):

        for handle in self.hooks:
            handle.remove()

        self.hooks.clear()
