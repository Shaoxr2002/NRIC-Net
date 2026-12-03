"""Normal-reference-guided candidate-region interaction for NRIC-Net.

Evidence is formed at each spatial location before any pooling. Local queries
and region summaries use the same evidence by default. Geometric partitioning adapts to
candidate extent and a fixed region budget; it is not learned segmentation.

Sparse pooling and query chunks avoid instance-by-channel-by-image expansion.
Ablations and controls construct only the trainable modules used by a run.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class NormalReferenceAdaptiveRegionInteraction(nn.Module):
    output_channels = 128

    def __init__(self, width=128, part_size=4, max_regions=64, heads=4,
                 chunk_size=16, query_chunk=1024,
                 learn_normal_reference=True, region_context=True,
                 region_aggregation="attention", local_mlp_hidden=0,
                 evidence_mode="full", context_mode="adaptive",
                 fixed_grid=4, window_size=8, query_uses_evidence=True,
                 region_kv_uses_evidence=True):
        super().__init__()
        if min(width, part_size, max_regions, heads, chunk_size, query_chunk) < 1:
            raise ValueError("Region dimensions and chunk sizes must be positive")
        if width % heads:
            raise ValueError("Region WIDTH must be divisible by HEADS")
        if region_aggregation not in {"attention", "mean"}:
            raise ValueError("Region AGGREGATION must be 'attention' or 'mean'")
        if local_mlp_hidden < 0 or int(local_mlp_hidden) != local_mlp_hidden:
            raise ValueError("LOCAL_MLP_HIDDEN must be a nonnegative integer")
        if local_mlp_hidden and region_context:
            raise ValueError("LOCAL_MLP_HIDDEN requires REGION_CONTEXT=false")
        evidence_channels = {
            "difference": width, "concat_difference": 3 * width,
            "reference_signed": 2 * width, "reference_absolute": 2 * width,
            "full": 3 * width,
        }
        if evidence_mode not in evidence_channels:
            raise ValueError(f"Unknown NRE EVIDENCE mode: {evidence_mode}")
        if evidence_mode in {"difference", "concat_difference"} and learn_normal_reference:
            raise ValueError("Raw-P evidence requires LEARN_NORMAL_REFERENCE=false")
        if context_mode not in {"adaptive", "fixed", "window"}:
            raise ValueError("CONTEXT_MODE must be 'adaptive', 'fixed', or 'window'")
        if min(fixed_grid, window_size) < 1 or any(
                int(value) != value for value in (fixed_grid, window_size)):
            raise ValueError("FIXED_GRID and WINDOW_SIZE must be positive integers")
        if context_mode == "fixed" and fixed_grid ** 2 > max_regions:
            raise ValueError("FIXED_GRID squared must not exceed MAX_REGIONS")
        if context_mode == "window" and region_aggregation != "attention":
            raise ValueError("Window context requires AGGREGATION='attention'")
        if not all(isinstance(flag, bool) for flag in (query_uses_evidence, region_kv_uses_evidence)):
            raise ValueError("Evidence routing flags must be booleans")
        if not (query_uses_evidence and region_kv_uses_evidence) and not (
                region_context and context_mode == "adaptive" and region_aggregation == "attention"):
            raise ValueError("Single-route evidence controls require adaptive candidate-region attention")
        self.query_uses_evidence = query_uses_evidence
        self.region_kv_uses_evidence = region_kv_uses_evidence
        self.width, self.heads = int(width), int(heads)
        self.part_size, self.max_regions = int(part_size), int(max_regions)
        self.chunk_size, self.query_chunk = int(chunk_size), int(query_chunk)
        self.learn_normal_reference = bool(learn_normal_reference)
        self.region_context = bool(region_context)
        self.region_aggregation = region_aggregation
        self.local_mlp_hidden = int(local_mlp_hidden)
        self.evidence_mode, self.context_mode = evidence_mode, context_mode
        self.fixed_grid, self.window_size = int(fixed_grid), int(window_size)

        if self.learn_normal_reference:
            self.normal_transition = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                nn.Conv2d(width, width, 1),
            )
            nn.init.zeros_(self.normal_transition[-1].weight)
            nn.init.zeros_(self.normal_transition[-1].bias)

        self.evidence_projection = nn.Sequential(
            nn.Conv2d(evidence_channels[evidence_mode], width, 1), nn.SiLU(),
        )
        self.local_fusion = nn.Sequential(
            nn.Conv2d(2 * width, width, 1), nn.SiLU(),
        )
        if self.region_context:
            # Region E/S means, relative centroid (x,y), effective area fraction.
            self.region_projection = nn.Sequential(
                nn.Linear(2 * width + 3, width), nn.SiLU(),
            )
            if self.region_aggregation == "attention":
                self.query_projection = nn.Linear(width, width)
                self.key_value_projection = nn.Linear(width, 2 * width)
            else:
                self.value_projection = nn.Linear(width, width)
            self.attention_output = nn.Linear(width, width)
        if self.local_mlp_hidden:
            self.local_mlp = nn.Sequential(
                nn.Conv2d(width, self.local_mlp_hidden, 1, bias=True), nn.SiLU(),
                nn.Conv2d(self.local_mlp_hidden, width, 1, bias=True),
            )
        readout_width = 2 * width if self.region_context else width
        self.output_projection = nn.Linear(readout_width, self.output_channels, bias=False)
        # All variants start from the unmodified official dense prediction.
        nn.init.zeros_(self.output_projection.weight)

    def normal_reference(self, P: Tensor) -> Tensor:
        pre = P.detach()
        if not self.learn_normal_reference:
            return pre
        return pre + self.normal_transition(pre)

    def normal_supervision(self, mu: Tensor, Q: Tensor, gt_instance_maps: Tensor,
                           damage_by_id: Sequence[Tensor]) -> Tensor:
        """Equal-instance SmoothL1 on GT no-damage buildings; only T learns."""
        if not self.learn_normal_reference:
            return Q.sum() * 0.0
        gt_instance_maps = gt_instance_maps.to(device=Q.device, dtype=torch.long)
        errors = F.smooth_l1_loss(mu.float(), Q.detach().float(), reduction="none").mean(1)
        total, count = errors.sum() * 0.0, 0
        for scene in range(Q.shape[0]):
            ids = torch.unique(gt_instance_maps[scene], sorted=True)
            ids = ids[ids > 0]
            labels = damage_by_id[scene].to(device=Q.device, dtype=torch.long)
            normal_ids = ids[labels[ids] == 1]
            count += normal_ids.numel()
            for start in range(0, normal_ids.numel(), self.chunk_size):
                chunk = normal_ids[start:start + self.chunk_size]
                masks = gt_instance_maps[scene][None] == chunk[:, None, None]
                area = F.adaptive_avg_pool2d(masks[:, None].float(), Q.shape[-2:])[:, 0]
                del masks
                mass = area.sum((1, 2))
                denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
                total = total + ((area * errors[scene][None]).sum((1, 2)) / denominator).sum()
        return total / max(count, 1)

    def _partition_details(self, coverage: Tensor):
        """GPU-only rectangular grid allocation without dropping support."""
        count, height, width = coverage.shape
        occupied = coverage > 0
        yy = torch.arange(height, device=coverage.device)
        xx = torch.arange(width, device=coverage.device)
        rows, cols = occupied.any(2), occupied.any(1)
        y0 = torch.where(rows, yy[None], height).amin(1)
        x0 = torch.where(cols, xx[None], width).amin(1)
        bh = (torch.where(rows, yy[None] + 1, 0).amax(1) - y0).clamp_min(1)
        bw = (torch.where(cols, xx[None] + 1, 0).amax(1) - x0).clamp_min(1)
        if self.context_mode == "fixed":
            # Fixed cells span each candidate's bbox, not the scene grid.
            nh = torch.full_like(bh, self.fixed_grid)
            nw = torch.full_like(bw, self.fixed_grid)
        else:
            nh = torch.div(bh + self.part_size - 1, self.part_size, rounding_mode="floor")
            nw = torch.div(bw + self.part_size - 1, self.part_size, rounding_mode="floor")
            scale = (nh.float() * nw.float() / self.max_regions).sqrt().clamp_min(1)
            nh = (nh / scale).floor().long().clamp(1, self.max_regions)
            nw = (nw / scale).floor().long().clamp_min(1)
            nw = torch.minimum(nw, torch.div(self.max_regions, nh, rounding_mode="floor"))
        ry = torch.div((yy[None] - y0[:, None]) * nh[:, None], bh[:, None], rounding_mode="floor")
        rx = torch.div((xx[None] - x0[:, None]) * nw[:, None], bw[:, None], rounding_mode="floor")
        ry = torch.minimum(ry.clamp_min(0), nh[:, None] - 1)
        rx = torch.minimum(rx.clamp_min(0), nw[:, None] - 1)
        region_ids = (ry[:, :, None] * nw[:, None, None] + rx[:, None, :]).flatten(1)
        region_ids = region_ids.masked_fill(~occupied.flatten(1), -1)
        mass = coverage.new_zeros((count, self.max_regions))
        mass.scatter_add_(1, region_ids.clamp_min(0), coverage.flatten(1))
        bounds = torch.stack((x0, y0, bw, bh), -1).float()
        return region_ids, mass, bounds

    def _partition(self, coverage: Tensor):
        """Return [N,HW] region IDs (-1 outside) and [N,MAX_REGIONS] mass."""
        region_ids, mass, _ = self._partition_details(coverage)
        return region_ids, mass

    def _regions(self, coverage: Tensor, descriptors: Tensor):
        region_ids, mass, bounds = self._partition_details(coverage)
        edges = (region_ids >= 0).nonzero(as_tuple=False)
        instance, position = edges.unbind(1)
        weights = coverage.flatten(1)[instance, position]
        row = instance * self.max_regions + region_ids[instance, position]
        assignment = torch.sparse_coo_tensor(
            torch.stack((row, position)), weights,
            (coverage.shape[0] * self.max_regions, descriptors.shape[0]),
            device=coverage.device,
        ).coalesce()
        pooled = torch.sparse.mm(assignment, descriptors.float())
        denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
        pooled = pooled.reshape(coverage.shape[0], self.max_regions, -1) / denominator[..., None]
        centroid = pooled[..., -2:]
        extent = bounds[:, None, 2:] - 1
        center = bounds[:, None, :2] + extent * 0.5
        relative_xy = 2 * (centroid - center) / extent.clamp_min(1)
        total_mass = mass.sum(1, keepdim=True)
        total_mass = torch.where(total_mass > 0, total_mass, torch.ones_like(total_mass))
        area_fraction = mass / total_mass
        region_input = torch.cat((pooled[..., :-2], relative_xy, area_fraction[..., None]), -1)
        valid = mass > 0
        region_input = region_input.masked_fill(~valid[..., None], 0)
        tokens = self.region_projection(region_input.to(descriptors.dtype))
        return tokens, valid, edges, weights, mass

    def _interact(self, local, query, key, value, valid):
        length = local.shape[0]
        q = query.reshape(1, length, self.heads, self.width // self.heads).transpose(1, 2)
        context = F.scaled_dot_product_attention(
            q, key[None], value[None], attn_mask=valid[None, None, None, :],
            dropout_p=0.0,
        )
        context = context.transpose(1, 2).reshape(length, self.width)
        context = self.attention_output(context)
        return self.output_projection(torch.cat((local, context), -1))

    def _mean_context(self, tokens: Tensor, mass: Tensor):
        """C1: shared per-instance context from area-weighted region values."""
        value = self.value_projection(F.layer_norm(tokens, (self.width,)))
        valid = mass > 0
        value = value.masked_fill(~valid[..., None], 0)
        total_mass = mass.sum(1, keepdim=True)
        denominator = torch.where(total_mass > 0, total_mass, torch.ones_like(total_mass))
        context = (value.float() * mass[..., None]).sum(1) / denominator
        return self.attention_output(context.to(value.dtype))

    def _mean_interact(self, local: Tensor, context: Tensor):
        context = context.expand(local.shape[0], -1)
        return self.output_projection(torch.cat((local, context), -1))

    def _local_correction(self, local_maps: Tensor, instance_maps: Tensor):
        """Local-only ablation: retain proposal-supported spatial correction.

        Every instance reads the same local vector at a feature cell. Thus
        coverage-weighted writeback and normalization reduce exactly to that
        vector on the union's occupied cells; no per-instance expansion is
        needed. No regional attention parameters are created in this variant.
        """
        coverage = F.adaptive_avg_pool2d(
            (instance_maps > 0)[:, None].float(), local_maps.shape[-2:],
        )
        local = local_maps.permute(0, 2, 3, 1)
        correction = self.output_projection(local).permute(0, 3, 1, 2)
        correction = correction * (coverage > 0).to(correction.dtype)
        proposal_counts = []
        for scene in instance_maps:
            ids = torch.unique(scene)
            proposal_counts.append((ids > 0).sum())
        return {
            "correction": correction,
            "proposal_counts": torch.stack(proposal_counts).long(),
            "region_counts": torch.zeros(
                instance_maps.shape[0], device=instance_maps.device, dtype=torch.long,
            ),
        }

    def _window_interact(self, local, query, key, value, valid):
        """Batched window attention; padded keys never participate."""
        batch, length, _ = local.shape
        q = query.reshape(batch, length, self.heads, self.width // self.heads).transpose(1, 2)
        context = F.scaled_dot_product_attention(
            q, key, value, attn_mask=valid[:, None, None, :], dropout_p=0.0,
        )
        context = context.transpose(1, 2).reshape(batch, length, self.width)
        context = self.attention_output(context)
        return self.output_projection(torch.cat((local, context), -1))

    def _window_correction(self, Q, S, evidence, local_maps, instance_maps):
        """Nonoverlapping feature windows with proposal-union-only writeback.

        Each used window supplies every real spatial E/S token, including
        background and neighboring buildings. Token geometry is relative to
        the valid window extent, with area 1 / valid-window-area. Windows are
        selected/chunked without any instance grouping in attention. Here
        region_counts counts real tokens across the used windows (not pooled
        instance regions); proposal_counts keeps its original meaning.
        """
        height, width = Q.shape[-2:]
        side = self.window_size
        windows_wide = (width + side - 1) // side
        coverage = F.adaptive_avg_pool2d(
            (instance_maps > 0)[:, None].float(), (height, width),
        )[:, 0]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=Q.device),
            torch.arange(width, device=Q.device), indexing="ij",
        )
        window_ids = (yy // side * windows_wide + xx // side).flatten()
        dy, dx = torch.meshgrid(
            torch.arange(side, device=Q.device),
            torch.arange(side, device=Q.device), indexing="ij",
        )
        dx, dy = dx.flatten(), dy.flatten()
        outputs, proposal_counts, region_counts = [], [], []
        for scene in range(Q.shape[0]):
            ids = torch.unique(instance_maps[scene], sorted=True)
            proposal_counts.append((ids > 0).sum())
            occupied = coverage[scene].flatten() > 0
            used_windows = torch.unique(window_ids[occupied], sorted=True)
            local = local_maps[scene].permute(1, 2, 0).reshape(-1, self.width)
            query = self.query_projection(F.layer_norm(local, (self.width,)))
            features = torch.cat((evidence[scene], S[scene]), 0).permute(1, 2, 0).reshape(-1, 2 * self.width)
            correction_sum = Q.new_zeros((height * width, self.output_channels), dtype=torch.float32)
            region_count = torch.zeros((), device=Q.device, dtype=torch.long)
            for start in range(0, used_windows.numel(), self.chunk_size):
                chunk = used_windows[start:start + self.chunk_size]
                x0, y0 = chunk % windows_wide * side, chunk // windows_wide * side
                x, y = x0[:, None] + dx[None], y0[:, None] + dy[None]
                valid = (x < width) & (y < height)
                positions = (y.clamp_max(height - 1) * width + x.clamp_max(width - 1)).long()
                valid_width = (width - x0).clamp_max(side).float()
                valid_height = (height - y0).clamp_max(side).float()
                extent_x, extent_y = valid_width[:, None] - 1, valid_height[:, None] - 1
                relative_xy = torch.stack((
                    2 * (dx[None].float() - extent_x * 0.5) / extent_x.clamp_min(1),
                    2 * (dy[None].float() - extent_y * 0.5) / extent_y.clamp_min(1),
                ), -1)
                area_fraction = (valid_width * valid_height).reciprocal()[:, None, None]
                token_input = torch.cat((features[positions], relative_xy,
                                         area_fraction.expand(-1, side * side, -1)), -1)
                token_input = token_input.masked_fill(~valid[..., None], 0)
                tokens = self.region_projection(token_input.to(features.dtype))
                kv = self.key_value_projection(F.layer_norm(tokens, (self.width,)))
                key, value = kv.reshape(-1, side * side, 2, self.heads,
                                        self.width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
                region_count = region_count + valid.sum()
                for low in range(0, side * side, self.query_chunk):
                    high = min(low + self.query_chunk, side * side)
                    query_positions = positions[:, low:high]
                    args = (local[query_positions], query[query_positions], key, value, valid)
                    if self.training and torch.is_grad_enabled() and side * side > self.query_chunk:
                        correction = checkpoint(self._window_interact, *args, use_reentrant=False,
                                                preserve_rng_state=False)
                    else:
                        correction = self._window_interact(*args)
                    supported = valid[:, low:high] & occupied[query_positions]
                    # Every cell has exactly one window; coverage-weighted
                    # normalization therefore reduces to union-supported output.
                    correction_sum.index_add_(0, query_positions[supported], correction[supported].float())
            outputs.append(correction_sum.to(Q.dtype).reshape(
                height, width, self.output_channels,
            ).permute(2, 0, 1))
            region_counts.append(region_count)
        return {"correction": torch.stack(outputs),
                "proposal_counts": torch.stack(proposal_counts).long(),
                "region_counts": torch.stack(region_counts)}

    def forward(self, Q: Tensor, S: Tensor, mu: Tensor, instance_maps: Tensor):
        """Return dense correction using candidate geometry, never GT labels."""
        reference = mu.detach()
        residual = Q - reference
        if self.evidence_mode == "difference":
            evidence_input = residual
        elif self.evidence_mode == "concat_difference":
            evidence_input = torch.cat((reference, Q, residual), 1)
        elif self.evidence_mode == "reference_signed":
            evidence_input = torch.cat((reference, residual), 1)
        elif self.evidence_mode == "reference_absolute":
            evidence_input = torch.cat((reference, residual.abs()), 1)
        else:
            evidence_input = torch.cat((reference, residual, residual.abs()), 1)
        evidence = self.evidence_projection(evidence_input)
        local_maps = self.local_fusion(torch.cat((S, evidence), 1))
        if self.local_mlp_hidden:
            local_maps = local_maps + self.local_mlp(local_maps)
        instance_maps = instance_maps.to(device=Q.device, dtype=torch.long)
        if not self.region_context:
            return self._local_correction(local_maps, instance_maps)
        if self.context_mode == "window":
            return self._window_correction(Q, S, evidence, local_maps, instance_maps)
        # Keep L_readout = fusion([S,E]) for the final [local,context] projection.
        # When Q must not see E, reuse the SAME projection weights with a zero E slot.
        query_maps = (local_maps if self.query_uses_evidence else
                      self.local_fusion(torch.cat((S, torch.zeros_like(evidence)), 1)))
        region_evidence = evidence if self.region_kv_uses_evidence else torch.zeros_like(evidence)
        height, width = Q.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=Q.device, dtype=torch.float32),
            torch.arange(width, device=Q.device, dtype=torch.float32), indexing="ij",
        )
        xy = torch.stack((xx, yy), -1).reshape(-1, 2)
        outputs, proposal_counts, region_counts = [], [], []
        for scene in range(Q.shape[0]):
            ids = torch.unique(instance_maps[scene], sorted=True)
            ids = ids[ids > 0]
            proposal_counts.append(ids.numel())
            local = local_maps[scene].permute(1, 2, 0).reshape(-1, self.width)
            if self.region_aggregation == "attention":
                q_source = (local if self.query_uses_evidence else
                            query_maps[scene].permute(1, 2, 0).reshape(-1, self.width))
                query = self.query_projection(F.layer_norm(q_source, (self.width,)))
            features = torch.cat((region_evidence[scene], S[scene]), 0).permute(1, 2, 0).reshape(-1, 2 * self.width)
            descriptors = torch.cat((features, xy), -1)
            correction_sum = Q.new_zeros((height * width, self.output_channels), dtype=torch.float32)
            coverage_sum = Q.new_zeros((height * width,), dtype=torch.float32)
            region_count = torch.zeros((), device=Q.device, dtype=torch.long)
            for start in range(0, ids.numel(), self.chunk_size):
                chunk_ids = ids[start:start + self.chunk_size]
                masks = instance_maps[scene][None] == chunk_ids[:, None, None]
                coverage = F.adaptive_avg_pool2d(masks[:, None].float(), (height, width))[:, 0]
                del masks
                tokens, valid, edges, weights, mass = self._regions(coverage, descriptors)
                region_count = region_count + valid.sum()
                if self.region_aggregation == "attention":
                    kv = self.key_value_projection(F.layer_norm(tokens, (self.width,)))
                    key, value = kv.reshape(-1, self.max_regions, 2, self.heads,
                                            self.width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
                else:
                    context = self._mean_context(tokens, mass)
                counts = torch.bincount(edges[:, 0], minlength=chunk_ids.numel()).cpu().tolist()
                offset = 0
                for instance, count in enumerate(counts):
                    for low in range(offset, offset + count, self.query_chunk):
                        high = min(low + self.query_chunk, offset + count)
                        positions = edges[low:high, 1]
                        if self.region_aggregation == "attention":
                            interact = self._interact
                            args = (local[positions], query[positions], key[instance],
                                    value[instance], valid[instance])
                        else:
                            interact = self._mean_interact
                            args = (local[positions], context[instance])
                        if self.training and torch.is_grad_enabled() and count > self.query_chunk:
                            correction = checkpoint(interact, *args, use_reentrant=False,
                                                    preserve_rng_state=False)
                        else:
                            correction = interact(*args)
                        weight = weights[low:high]
                        correction_sum.index_add_(0, positions, correction.float() * weight[:, None])
                        coverage_sum.index_add_(0, positions, weight)
                    offset += count
            denominator = torch.where(coverage_sum > 0, coverage_sum, torch.ones_like(coverage_sum))
            correction = (correction_sum / denominator[:, None]).to(Q.dtype)
            outputs.append(correction.reshape(height, width, self.output_channels).permute(2, 0, 1))
            region_counts.append(region_count)
        return {"correction": torch.stack(outputs),
                "proposal_counts": torch.tensor(proposal_counts, device=Q.device, dtype=torch.long),
                "region_counts": torch.stack(region_counts)}


__all__ = ["NormalReferenceAdaptiveRegionInteraction"]
