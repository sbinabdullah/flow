# -*- coding: utf-8 -*-
"""Unit tests for FLOW modules (Modal Alignment, Prompts, LoRA Model, DLinear, Dataset)."""

import os
import unittest

import torch

from flow.dataset import load_flow_dataset
from flow.dlinear import DLinear
from flow.modal_alignment import ModalAlignmentLayer, compute_num_patches
from flow.model import FLOWModel
from flow.prompts import build_structured_prompts
from utils.compression import flatten_params, load_flat_params_


class TestFLOWModules(unittest.TestCase):
    def test_modal_alignment_patching_and_replication(self):
        # Exact division: (96 - 16) / 8 + 1 = 11 patches, 0 pad
        n_patches, r_pad = compute_num_patches(96, 16, 8)
        self.assertEqual((n_patches, r_pad), (11, 0))

        # Non-exact division: 96 with patch=16, stride=10 -> needs right_pad=0? (96-16)=80, div by 10 -> 9
        # Try patch=16, stride=12 -> (96-16)=80, 80%12=8 -> pad 4 -> (100-16)/12 + 1 = 8
        n_patches2, r_pad2 = compute_num_patches(96, 16, 12)
        self.assertEqual((n_patches2, r_pad2), (8, 4))

        layer = ModalAlignmentLayer(l_hist=96, patch_len=16, stride=12, d_model=32, d_llm=64)
        x = torch.randn(4, 96) * 5.0 + 10.0
        e_ts, mu, sigma = layer(x)
        self.assertEqual(tuple(e_ts.shape), (4, 8, 64))
        self.assertEqual(tuple(mu.shape), (4, 1))
        self.assertEqual(tuple(sigma.shape), (4, 1))
        self.assertTrue((sigma > 0).all().item())

    def test_structured_prompts(self):
        t = torch.linspace(0, 1, 96).unsqueeze(0)
        x = torch.cat([t, 1.0 - t], dim=0)  # sample 0 upward, sample 1 downward
        prompts = build_structured_prompts(x, dataset_name='Milano', traffic_type='net')
        self.assertEqual(len(prompts), 2)
        self.assertIn('[DATA]', prompts[0])
        self.assertIn('[TASK]', prompts[0])
        self.assertIn('[STATS]', prompts[0])
        self.assertIn('upward', prompts[0])
        self.assertIn('downward', prompts[1])

    def test_flow_mock_lora_forward_backward_and_trainable_only_sync(self):
        model = FLOWModel(
            backbone='mock',
            l_hist=96,
            horizon=24,
            patch_len=16,
            stride=8,
            d_model=32,
            lora_r=4,
            lora_alpha=8,
        )
        summary = model.param_summary()
        self.assertGreater(summary['trainable_params'], 0)
        self.assertLess(summary['trainable_params'], summary['total_params'])

        # Base embeddings must remain frozen
        self.assertFalse(model.llm.get_input_embeddings().weight.requires_grad)

        x = torch.randn(3, 96)
        y = torch.randn(3, 24)
        y_hat = model(x)
        self.assertEqual(tuple(y_hat.shape), (3, 24))

        loss = torch.nn.functional.mse_loss(y_hat, y)
        loss.backward()

        # Verify trainable_only flatten/load roundtrip
        w = flatten_params(model, trainable_only=True)
        self.assertEqual(w.numel(), int(summary['trainable_params']))
        w_shifted = w + 0.01
        load_flat_params_(model, w_shifted, trainable_only=True)
        self.assertTrue(torch.allclose(flatten_params(model, trainable_only=True), w_shifted))

    def test_flow_fedgcc_lora_compression_and_correlation(self):
        """Verify Top-gamma sparsification + error feedback + correlation on FLOW trainable params."""
        from utils.compression import correlation_aggregate, top_k_sparsify

        model = FLOWModel(backbone='mock', l_hist=96, horizon=24, patch_len=16, stride=8, d_model=32, lora_r=4)
        w0 = flatten_params(model, trainable_only=True)
        d = w0.numel()

        torch.manual_seed(42)
        e_states = [torch.zeros(d) for _ in range(4)]
        raw_grads = [torch.randn(d) * 0.01 for _ in range(4)]
        sparse_grads = []
        for i, g in enumerate(raw_grads):
            u = e_states[i] + g
            q, nnz = top_k_sparsify(u, ratio=0.01)
            self.assertEqual(nnz, max(1, int(d * 0.01)))
            e_states[i] = u - q
            self.assertTrue(torch.allclose(q + e_states[i], u, atol=1e-6))
            sparse_grads.append(q)

        g_agg, corr = correlation_aggregate(sparse_grads, strategy='k-relevant', k=2)
        self.assertEqual(g_agg.shape, w0.shape)
        self.assertEqual(tuple(corr.shape), (4, 4))
        self.assertFalse(torch.isnan(g_agg).any().item())

    def test_dlinear_shape_and_step(self):
        model = DLinear(l_hist=96, horizon=24)
        x = torch.randn(8, 96)
        out = model(x)
        self.assertEqual(tuple(out.shape), (8, 24))
        out.mean().backward()

    def test_flow_dataset_real_milano_if_present(self):
        if not os.path.exists('dataset/milano.h5'):
            self.skipTest('dataset/milano.h5 not present')
        train_full, test_full, cells = load_flow_dataset(
            file_name='milano.h5', traffic_type='net', num_bs=10, l_hist=96, horizon=24, data_frac=1.0, seed=1
        )
        self.assertEqual(len(cells), 10)
        c0 = cells[0]
        self.assertEqual(train_full[c0][0].shape[1], 96)
        self.assertEqual(train_full[c0][1].shape[1], 24)
        # Last 7 days = 168h -> 168 - 24 + 1 = 145 test windows
        self.assertEqual(test_full[c0][0].shape, (145, 96))
        self.assertEqual(test_full[c0][1].shape, (145, 24))

        # Few-shot 5%
        train_5, _, _ = load_flow_dataset(
            file_name='milano.h5', traffic_type='net', num_bs=10, l_hist=96, horizon=24, data_frac=0.05, seed=1
        )
        self.assertLess(train_5[c0][0].shape[0], train_full[c0][0].shape[0])
        self.assertGreaterEqual(train_5[c0][0].shape[0], 1)


if __name__ == '__main__':
    unittest.main()
