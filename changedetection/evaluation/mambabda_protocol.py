"""ChangeMamba BDATrainer scoring, shared by NRIC validation and evaluation."""

import numpy as np

from .binary import BinaryChangeEvaluator
from .damage import DamageClassificationEvaluator

METRIC_PROTOCOL = 'changemamba_bda_v1'
DAMAGE_TRUE_LABELS = ('background', 'no_damage', 'minor', 'major', 'destroyed')
DAMAGE_PRED_LABELS = DAMAGE_TRUE_LABELS


class MambaBDAAccumulator:
    """Keep all five damage rows: GT background can occur on loc-GT support.

    Its predictions contribute false positives to the four reported classes,
    exactly as in BDATrainer. No predicted-localization gating is performed.
    """

    def __init__(self):
        self.loc_evaluator = BinaryChangeEvaluator()
        self.damage_evaluator = DamageClassificationEvaluator(num_classes=5)
        self.localization = self.loc_evaluator.confusion_matrix
        self.damage = self.damage_evaluator.confusion_matrix

    def update(self, localization_prediction, damage_prediction,
               localization_target, damage_target):
        lt = np.asarray(localization_target)
        dt = np.asarray(damage_target)
        dp = np.asarray(damage_prediction)
        self.loc_evaluator.add_batch(lt, localization_prediction)
        building = lt > 0
        self.damage_evaluator.add_batch(dt[building], dp[building])

    def metrics(self):
        loc = self.loc_evaluator.compute()
        damage = self.damage_evaluator.compute()
        return {
            'score': float(0.3 * loc.f1 + 0.7 * damage.harmonic_mean_f1),
            'localization_f1': loc.f1,
            'damage_f1': damage.harmonic_mean_f1,
            **{f'df1_{name}': float(value) for name, value in zip(
                DAMAGE_TRUE_LABELS[1:], damage.per_class_f1)},
        }


def metrics_from_counts(localization, damage):
    accumulator = MambaBDAAccumulator()
    accumulator.localization[...] = localization
    accumulator.damage[...] = damage
    return accumulator.metrics()
