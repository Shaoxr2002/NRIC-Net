"""Detached connected-component proposals for NRIC-Net train and inference."""

import cv2
import numpy as np
import torch


@torch.no_grad()
def extract_instances(localization_logits, inference_config):
    """Return contiguous positive candidate IDs, with zero for background.

    The same probability threshold and connected-component rule is used during
    training and inference. Proposals organize feature interaction; they do not
    gate damage logits. No GT masks or damage labels are accepted here.
    """
    if localization_logits.ndim != 4 or localization_logits.shape[1] != 2:
        raise ValueError("localization_logits must have shape [B, 2, H, W]")
    threshold = float(inference_config["PROPOSAL_THRESHOLD"])
    min_area = int(inference_config["MIN_INSTANCE_AREA"])
    connectivity = int(inference_config["CONNECTIVITY"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("PROPOSAL_THRESHOLD must be between zero and one")
    if min_area < 1:
        raise ValueError("MIN_INSTANCE_AREA must be positive")
    if connectivity not in (4, 8):
        raise ValueError("CONNECTIVITY must be 4 or 8")
    if min(localization_logits.shape[-2:]) < 1:
        raise ValueError("localization spatial dimensions must be positive")
    if localization_logits.shape[0] == 0:
        return torch.empty(
            (0, *localization_logits.shape[-2:]), dtype=torch.int32,
            device=localization_logits.device,
        )

    probability = localization_logits.detach().softmax(1)[:, 1].cpu().numpy()
    maps = []
    for image in probability:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (image > threshold).astype(np.uint8), connectivity=connectivity,
        )
        keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1
        lookup = np.zeros(count, dtype=np.int32)
        lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
        maps.append(lookup[labels])
    return torch.from_numpy(np.stack(maps)).to(localization_logits.device)


__all__ = ["extract_instances"]
