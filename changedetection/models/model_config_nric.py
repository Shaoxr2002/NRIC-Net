"""Translate NRIC-Net's plain YAML mapping into official VSSM arguments."""

from collections.abc import Mapping


def get_vssm_kwargs(config: Mapping) -> dict:
    model = config.get("MODEL", {})
    vssm = {
        "PATCH_SIZE": 4, "IN_CHANS": 3, "DEPTHS": [2, 2, 4, 2],
        "EMBED_DIM": 96, "SSM_D_STATE": 1, "SSM_RATIO": 2.0,
        "SSM_RANK_RATIO": 2.0, "SSM_DT_RANK": "auto",
        "SSM_ACT_LAYER": "silu", "SSM_CONV": 3, "SSM_CONV_BIAS": False,
        "SSM_DROP_RATE": 0.0, "SSM_INIT": "v0", "SSM_FORWARDTYPE": "v3noz",
        "MLP_RATIO": 4.0, "MLP_ACT_LAYER": "gelu", "MLP_DROP_RATE": 0.0,
        "PATCH_NORM": True, "NORM_LAYER": "ln2d", "DOWNSAMPLE": "v3",
        "PATCHEMBED": "v2", "GMLP": False,
    }
    vssm.update(model.get("VSSM", {}))
    return dict(
        patch_size=vssm["PATCH_SIZE"], in_chans=vssm["IN_CHANS"],
        num_classes=model.get("NUM_CLASSES", 1000),
        depths=vssm["DEPTHS"], dims=vssm["EMBED_DIM"],
        ssm_d_state=vssm["SSM_D_STATE"], ssm_ratio=vssm["SSM_RATIO"],
        ssm_rank_ratio=vssm["SSM_RANK_RATIO"],
        ssm_dt_rank=("auto" if vssm["SSM_DT_RANK"] == "auto" else int(vssm["SSM_DT_RANK"])),
        ssm_act_layer=vssm["SSM_ACT_LAYER"], ssm_conv=vssm["SSM_CONV"],
        ssm_conv_bias=vssm["SSM_CONV_BIAS"], ssm_drop_rate=vssm["SSM_DROP_RATE"],
        ssm_init=vssm["SSM_INIT"], forward_type=vssm["SSM_FORWARDTYPE"],
        mlp_ratio=vssm["MLP_RATIO"], mlp_act_layer=vssm["MLP_ACT_LAYER"],
        mlp_drop_rate=vssm["MLP_DROP_RATE"],
        drop_path_rate=model.get("DROP_PATH_RATE", 0.2),
        patch_norm=vssm["PATCH_NORM"], norm_layer=vssm["NORM_LAYER"],
        downsample_version=vssm["DOWNSAMPLE"], patchembed_version=vssm["PATCHEMBED"],
        gmlp=vssm["GMLP"],
        use_checkpoint=config.get("TRAIN", {}).get("USE_CHECKPOINT", False),
    )


__all__ = ["get_vssm_kwargs"]
