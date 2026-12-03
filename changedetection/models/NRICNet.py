"""NRIC-Net: normal-reference-guided instance-region context for pixel BDA.

Official Tiny-VSS/STSS features feed one damage head after a spatial candidate-
region correction. Predicted candidates are shared by training and inference;
GT instance maps supervise only the optional normal-reference predictor.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from changedetection.checkpoints import (
    format_checkpoint_load_report,
    load_encoder_pretrained_weights,
)
from .ChangeDecoder import ChangeDecoder
from .SemanticDecoder import SemanticDecoder
from .builders import build_backbone, build_head, resolve_decoder_components, resize_to_input
from .instance_regions_nric import NormalReferenceAdaptiveRegionInteraction
from .local_projection_nric import ChannelLayerNorm, SharedLocalProjection
from .model_config_nric import get_vssm_kwargs
from .proposals_nric import extract_instances


class NRICNet(nn.Module):
    """Full official STSS plus normal-reference-guided candidate-region context."""

    def __init__(self, *, pretrained=None, width=128, part_size=4,
                 max_regions=64, heads=4, chunk_size=16, query_chunk=1024,
                 learn_normal_reference=True, region_context=True,
                 region_aggregation="attention", local_mlp_hidden=0,
                 evidence_mode="full", context_mode="adaptive",
                 fixed_grid=4, window_size=8, query_uses_evidence=True,
                 region_kv_uses_evidence=True,
                 inference_cfg: Mapping | None = None, **vssm_kwargs):
        super().__init__()
        self.encoder = build_backbone(pretrained=None, **vssm_kwargs)
        self.encoder_pretrain_report = None
        if pretrained is not None:
            report = load_encoder_pretrained_weights(self.encoder, str(pretrained))
            print(format_checkpoint_load_report(report, title="PRETRAIN Load"))
            if not report["loaded_keys"] or report["mismatched_keys"]:
                raise ValueError(
                    "Encoder pretrained weights have zero matches or incompatible "
                    "tensor shapes; use the checkpoint matching MODEL.VSSM."
                )
            self.encoder_pretrain_report = report

        norm, ssm_act, mlp_act, decoder_kwargs = resolve_decoder_components(vssm_kwargs)
        decoder_options = dict(
            encoder_dims=self.encoder.dims, channel_first=self.encoder.channel_first,
            norm_layer=norm, ssm_act_layer=ssm_act, mlp_act_layer=mlp_act,
            **decoder_kwargs,
        )
        self.decoder_damage = ChangeDecoder(**decoder_options)
        self.decoder_building = SemanticDecoder(**decoder_options)
        self.main_clf = build_head(out_channels=5)
        self.aux_clf = build_head(out_channels=2)
        self.local_projection = SharedLocalProjection(self.encoder.dims, width)
        # S_raw retains its unchanged path to the official pixel classifier.
        self.stss_projection = nn.Sequential(
            nn.Conv2d(128, width, kernel_size=1, bias=False), ChannelLayerNorm(),
        )
        self.instance_interaction = NormalReferenceAdaptiveRegionInteraction(
            width=width, part_size=part_size, max_regions=max_regions, heads=heads,
            chunk_size=chunk_size, query_chunk=query_chunk,
            learn_normal_reference=learn_normal_reference, region_context=region_context,
            region_aggregation=region_aggregation, local_mlp_hidden=local_mlp_hidden,
            evidence_mode=evidence_mode, context_mode=context_mode,
            fixed_grid=fixed_grid, window_size=window_size,
            query_uses_evidence=query_uses_evidence, region_kv_uses_evidence=region_kv_uses_evidence,
        )
        self.inference_cfg = dict(inference_cfg or {
            "PROPOSAL_THRESHOLD": 0.0025, "MIN_INSTANCE_AREA": 1, "CONNECTIVITY": 8,
        })

    def prepare_scene(self, pre: torch.Tensor, post: torch.Tensor) -> dict:
        """Compute all mask-independent scene features exactly once."""
        pre_features = self.encoder(pre)
        post_features = self.encoder(post)
        loc_logits = resize_to_input(self.aux_clf(self.decoder_building(pre_features)), pre)
        p = self.local_projection(pre_features)
        q = self.local_projection(post_features)
        s_raw = self.decoder_damage(pre_features, post_features)
        mu = self.instance_interaction.normal_reference(p)
        return {"loc_logits": loc_logits, "P": p.detach(), "Q": q, "mu": mu,
                "S_raw": s_raw, "S_scan": self.stss_projection(s_raw)}

    def predict_damage(self, prepared: Mapping, instance_maps=None) -> dict:
        """Predict dense damage logits without proposal/GT output gating."""
        if instance_maps is None:
            instance_maps = extract_instances(prepared["loc_logits"], self.inference_cfg)
        interaction = self.instance_interaction(
            prepared["Q"], prepared["S_scan"], prepared["mu"], instance_maps,
        )
        fused = prepared["S_raw"] + interaction["correction"]
        damage_logits = F.interpolate(
            self.main_clf(fused), size=prepared["loc_logits"].shape[-2:],
            mode="bilinear", align_corners=False,
        )
        return {"damage_logits": damage_logits,
                "proposal_counts": interaction["proposal_counts"],
                "region_counts": interaction["region_counts"]}

    def forward(self, pre, post, gt_instance_maps=None, damage_by_id=None) -> dict:
        prepared = self.prepare_scene(pre, post)
        result = self.predict_damage(prepared)
        if self.instance_interaction.learn_normal_reference and gt_instance_maps is not None:
            if damage_by_id is None:
                raise ValueError("GT normal supervision requires damage_by_id")
            normal_loss = self.instance_interaction.normal_supervision(
                prepared["mu"], prepared["Q"], gt_instance_maps, damage_by_id,
            )
        else:
            normal_loss = prepared["Q"].sum() * 0.0
        return {"loc_logits": prepared["loc_logits"], "normal_loss": normal_loss, **result}


def build_nric_model(config: Mapping, pretrained=None) -> NRICNet:
    regions = config.get("MODEL", {}).get("REGIONS", {})
    ablation = config.get("MODEL", {}).get("ABLATION", {})
    nre = config.get("MODEL", {}).get("NRE", {})
    return NRICNet(
        pretrained=pretrained,
        width=int(regions.get("WIDTH", 128)),
        part_size=int(regions.get("PART_SIZE", 4)),
        max_regions=int(regions.get("MAX_REGIONS", 64)),
        heads=int(regions.get("HEADS", 4)),
        chunk_size=int(regions.get("CHUNK_SIZE", 16)),
        query_chunk=int(regions.get("QUERY_CHUNK", 1024)),
        learn_normal_reference=bool(ablation.get("LEARN_NORMAL_REFERENCE", True)),
        region_context=bool(ablation.get("REGION_CONTEXT", True)),
        region_aggregation=str(regions.get("AGGREGATION", "attention")),
        local_mlp_hidden=int(ablation.get("LOCAL_MLP_HIDDEN", 0)),
        evidence_mode=str(nre.get("EVIDENCE", "full")),
        context_mode=str(regions.get("CONTEXT_MODE", "adaptive")),
        fixed_grid=int(regions.get("FIXED_GRID", 4)),
        window_size=int(regions.get("WINDOW_SIZE", 8)),
        query_uses_evidence=regions.get("QUERY_USES_EVIDENCE", True),
        region_kv_uses_evidence=regions.get("REGION_KV_USES_EVIDENCE", True),
        inference_cfg=config["INFERENCE"],
        **get_vssm_kwargs(config),
    )


__all__ = ["NRICNet", "build_nric_model"]
