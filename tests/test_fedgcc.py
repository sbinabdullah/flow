# -*- coding: utf-8 -*-
"""Unit tests for FedGCC compression, error feedback, and correlation aggregation."""

import unittest

import torch

from utils.compression import (
    correlation_aggregate,
    flatten_params,
    load_flat_params_,
    pearson_correlation_matrix,
    top_k_sparsify,
)
from utils.metrics import CommTracker
from utils.models import TrafficMLP


class TestFedGCCPrimitives(unittest.TestCase):
    def test_flatten_and_load_roundtrip(self):
        model = TrafficMLP(input_dim=6, hidden_dim=32, out_dim=1)
        flat = flatten_params(model)
        self.assertEqual(flat.ndim, 1)
        expected = sum(p.numel() for p in model.parameters())
        self.assertEqual(flat.numel(), expected)

        shifted = flat + 1.5
        load_flat_params_(model, shifted)
        reloaded = flatten_params(model)
        self.assertTrue(torch.allclose(reloaded, shifted))

    def test_top_k_sparsify_ratios_and_magnitudes(self):
        vec = torch.tensor([1.2, 0.2, 0.1, -0.9, 0.4], dtype=torch.float32)

        # Matches Fig. 3 of FedGCC paper: gamma=0.2 keeps 1 element (1.2), gamma=0.4 keeps 2 (1.2, -0.9)
        q20, nnz20 = top_k_sparsify(vec, 0.2)
        self.assertEqual(nnz20, 1)
        self.assertEqual(int((q20 != 0).sum().item()), 1)
        self.assertAlmostEqual(float(q20[0].item()), 1.2, places=6)

        q40, nnz40 = top_k_sparsify(vec, 0.4)
        self.assertEqual(nnz40, 2)
        self.assertEqual(int((q40 != 0).sum().item()), 2)
        self.assertAlmostEqual(float(q40[0].item()), 1.2, places=6)
        self.assertAlmostEqual(float(q40[3].item()), -0.9, places=6)

        q100, nnz100 = top_k_sparsify(vec, 1.0)
        self.assertEqual(nnz100, 5)
        self.assertTrue(torch.equal(q100, vec))

    def test_error_feedback_conservation(self):
        """Sum of transmitted compressed grads + final residual must equal sum of true grads."""
        torch.manual_seed(0)
        d = 500
        e = torch.zeros(d)
        sum_true = torch.zeros(d)
        sum_sent = torch.zeros(d)

        for _ in range(30):
            g = torch.randn(d)
            sum_true += g
            u = e + g
            q, nnz = top_k_sparsify(u, ratio=0.05)
            self.assertEqual(nnz, 25)
            e = u - q
            sum_sent += q

        self.assertTrue(torch.allclose(sum_sent + e, sum_true, atol=1e-5))

    def test_pearson_correlation_and_zero_variance_safety(self):
        g0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        g1 = torch.tensor([2.0, 4.0, 6.0, 8.0])      # corr = +1
        g2 = torch.tensor([-1.0, -2.0, -3.0, -4.0])  # corr = -1
        g3 = torch.zeros(4)                          # zero variance -> must not produce NaN

        corr = pearson_correlation_matrix(torch.stack([g0, g1, g2, g3], dim=0))
        self.assertFalse(torch.isnan(corr).any().item())
        self.assertTrue(torch.allclose(corr, corr.T, atol=1e-6))
        self.assertTrue(torch.allclose(torch.diag(corr), torch.ones(4), atol=1e-6))
        self.assertAlmostEqual(float(corr[0, 1].item()), 1.0, places=5)
        self.assertAlmostEqual(float(corr[0, 2].item()), -1.0, places=5)
        self.assertAlmostEqual(float(corr[0, 3].item()), 0.0, places=5)

    def test_correlation_aggregation_strategies(self):
        # Two identical positive clients + one opposite outlier
        a = torch.tensor([1.0, 2.0, 3.0, 4.0])
        b = torch.tensor([1.0, 2.0, 3.0, 4.0])
        c = torch.tensor([-1.0, -2.0, -3.0, -4.0])

        # k=2: a pairs with {a,b}, b pairs with {a,b}, c pairs with {c, a or b}
        g_k, corr = correlation_aggregate([a, b, c], strategy='k-relevant', k=2)
        self.assertEqual(g_k.shape, a.shape)
        self.assertFalse(torch.isnan(g_k).any().item())

        # delta=0.5: a->mean(a,b)=a, b->mean(a,b)=a, c->c; global = (a + a + c)/3 = a/3
        g_d, _ = correlation_aggregate([a, b, c], strategy='delta-threshold', delta=0.5)
        self.assertTrue(torch.allclose(g_d, (a + b + c) / 3.0, atol=1e-6))

        # all-correlated: softmax weights give higher total weight to coherent pair (a, b) than outlier c
        g_all, _ = correlation_aggregate([a, b, c], strategy='all-correlated')
        g_mean, _ = correlation_aggregate([a, b, c], strategy='mean')
        # Projection along a should be stronger under all-correlated than plain mean
        self.assertGreater(float(torch.dot(g_all, a).item()), float(torch.dot(g_mean, a).item()))

    def test_comm_tracker_sparse_reduction(self):
        d = 17537  # TrafficMLP(6, 128, 1)
        dense_comm = CommTracker()
        sparse_comm = CommTracker()

        for _ in range(200):
            dense_comm.record_dense_upload(d, num_clients=10)
            sparse_comm.record_sparse_upload([max(1, int(d * 0.01))] * 10, value_bytes=4, index_bytes=4)

        ratio = dense_comm.uplink_bytes / sparse_comm.uplink_bytes
        self.assertGreater(ratio, 45.0)
        self.assertLess(ratio, 55.0)


if __name__ == '__main__':
    unittest.main()
