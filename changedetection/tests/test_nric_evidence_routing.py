"""CPU regression tests for evidence routing in adaptive NRIC attention.

Run: python changedetection/tests/test_nric_evidence_routing.py
NRIC_REGIONS_FILE can point to a staged copy of instance_regions_nric.py.
"""
import importlib.util
import os
from pathlib import Path
import unittest

import torch


def _load_ari():
    if "NRIC_REGIONS_FILE" in os.environ:
        source = Path(os.environ["NRIC_REGIONS_FILE"])
    else:
        rel = Path("changedetection/models/instance_regions_nric.py")
        source = next(p / rel for p in Path(__file__).resolve().parents if (p / rel).is_file())
    spec = importlib.util.spec_from_file_location("test_target_nric_regions", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NormalReferenceAdaptiveRegionInteraction


ARI = _load_ari()


class EvidenceRoutingTest(unittest.TestCase):
    width = 8

    def setUp(self):
        torch.manual_seed(7349)
        self.settings = dict(width=self.width, heads=2, part_size=2, max_regions=12,
                             chunk_size=2, query_chunk=1024)
        base = ARI(**self.settings).eval()
        # The production model starts with G=0; use a nonzero head to exercise attention.
        with torch.no_grad():
            base.output_projection.weight.normal_(0, 0.1)
        self.state = base.state_dict()
        self.post, self.semantic, self.reference = [torch.randn(1, self.width, 5, 6)
                                                    for _ in range(3)]
        self.other_post = self.post + torch.randn_like(self.post)
        self.ids = torch.zeros(1, 5, 6, dtype=torch.long)
        self.ids[:, 1:4, 1:5] = 1

    def block(self, **routing):
        model = ARI(**self.settings, **routing).eval()
        # Also checks that routing adds no learned parameters or checkpoint keys.
        model.load_state_dict(self.state, strict=True)
        return model

    def observed(self, model, post):
        found = {}

        def tap(name):
            def hook(_module, _inputs, output):
                found[name] = output.detach().clone()
            return hook

        handles = [model.query_projection.register_forward_hook(tap("query")),
                   model.key_value_projection.register_forward_hook(tap("kv"))]
        try:
            with torch.no_grad():
                out = model(post, self.semantic, self.reference, self.ids)
        finally:
            for handle in handles:
                handle.remove()
        found["key"], found["value"] = found.pop("kv").chunk(2, dim=-1)
        return found, out

    def test_projection_responses_and_a0_default(self):
        original = self.block()
        base_taps, base_out = self.observed(original, self.post)
        for q_on, kv_on in ((True, True), (True, False), (False, True)):
            with self.subTest(query=q_on, kv=kv_on):
                model = self.block(query_uses_evidence=q_on, region_kv_uses_evidence=kv_on)
                taps, out = self.observed(model, self.post)
                changed, _ = self.observed(model, self.other_post)
                # S, mu, candidate masks, and weights are unchanged. Perturbing post
                # tests only its contribution through the normal-reference evidence.
                for label, uses_evidence in (("query", q_on), ("key", kv_on), ("value", kv_on)):
                    if uses_evidence:
                        torch.testing.assert_close(taps[label], base_taps[label])
                        self.assertGreater((taps[label] - changed[label]).abs().max().item(), 1e-5)
                    else:
                        torch.testing.assert_close(taps[label], changed[label], rtol=0, atol=0)
                for label in ("proposal_counts", "region_counts"):
                    torch.testing.assert_close(out[label], base_out[label])
                if q_on and kv_on:
                    torch.testing.assert_close(out["correction"], base_out["correction"], rtol=0, atol=0)

    def test_training_backward_with_query_chunks(self):
        for q_on, kv_on in ((True, False), (False, True)):
            with self.subTest(query=q_on, kv=kv_on):
                model = self.block(query_uses_evidence=q_on, region_kv_uses_evidence=kv_on).train()
                model.query_chunk = 2  # exercise the same checkpointed branch as dense candidates
                model(self.post, self.semantic, self.reference, self.ids)["correction"].square().sum().backward()
                for layer in (model.query_projection, model.key_value_projection, model.local_fusion[0]):
                    self.assertTrue(torch.isfinite(layer.weight.grad).all())
                    self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_direct_local_readout_always_preserves_e(self):
        # Make G depend only on the local half of [local, context]. Compare with
        # the complete, ungated L = local_fusion([S,E]) and check the gradient.
        for q_on, kv_on in ((True, True), (True, False), (False, True)):
            with self.subTest(query=q_on, kv=kv_on):
                model = self.block(query_uses_evidence=q_on, region_kv_uses_evidence=kv_on)
                with torch.no_grad():
                    head = model.output_projection.weight
                    head.zero_()
                    head[:self.width, :self.width].copy_(torch.eye(self.width))
                post = self.post.clone().requires_grad_(True)
                correction = model(post, self.semantic, self.reference, self.ids)["correction"]
                with torch.no_grad():
                    residual = post - self.reference
                    evidence = model.evidence_projection(torch.cat((self.reference, residual, residual.abs()), 1))
                    local = model.local_fusion(torch.cat((self.semantic, evidence), 1))
                    expected = local * (self.ids[:, None] > 0)
                torch.testing.assert_close(correction[:, :self.width], expected)
                self.assertEqual(correction[:, self.width:].count_nonzero().item(), 0)
                correction.square().sum().backward()
                self.assertGreater(post.grad.abs().sum().item(), 0)
                self.assertGreater(model.evidence_projection[0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
