"""Official dense CE/Lovasz objectives plus normal-reference supervision."""
import torch
import torch.nn.functional as F

from changedetection.utils_func.lovasz_loss import lovasz_softmax


def segmentation_terms(logits, target):
    if not torch.any(target != 255):
        zero = logits.sum() * 0.0
        return zero, zero
    return (F.cross_entropy(logits, target, ignore_index=255),
            lovasz_softmax(logits.softmax(1), target, ignore=255))


def nric_loss(output, localization, damage, normal_weight):
    ce_loc, lovasz_loc = segmentation_terms(output['loc_logits'], localization)
    ce_damage, lovasz_damage = segmentation_terms(output['damage_logits'], damage)
    normal = output['normal_loss']
    total = ce_loc + 0.5 * lovasz_loc + ce_damage + 0.75 * lovasz_damage
    total = total + float(normal_weight) * normal
    # Match official console terms, while CSV retains every actual loss term.
    return total, {
        'loc_loss': (ce_loc + lovasz_loc).detach(),
        'clf_loss': (ce_damage + lovasz_damage).detach(),
        'ce_loc': ce_loc.detach(), 'lovasz_loc': lovasz_loc.detach(),
        'ce_damage': ce_damage.detach(), 'lovasz_damage': lovasz_damage.detach(),
        'normal_loss': normal.detach(), 'total_loss': total.detach(),
        'proposal_count': output['proposal_counts'].float().mean().detach(),
    }
