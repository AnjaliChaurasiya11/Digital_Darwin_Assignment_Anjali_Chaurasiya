import unittest

import torch
from torch.nn import functional as F

from scratch import sdpa


class AttentionTests(unittest.TestCase):
    def test_uniform_queries_are_mean_of_values(self):
        q = torch.zeros(1, 1, 2, 1)
        k = torch.ones(1, 1, 3, 1)
        v = torch.tensor([[[[2.0], [3.0], [7.0]]]])
        torch.testing.assert_close(sdpa(q, k, v), torch.full_like(q, 4))

    def test_masks_match_reference(self):
        rng = torch.Generator().manual_seed(17)
        for causal, use_padding in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(causal=causal, padding=use_padding):
                q = torch.rand(2, 3, 4 if causal else 2, 8, generator=rng, dtype=torch.float64)
                k = torch.rand(2, 3, 4, 8, generator=rng, dtype=torch.float64)
                v = torch.rand(2, 3, 4, 8, generator=rng, dtype=torch.float64)
                padding = torch.tensor([[True, False, True, False], [True, True, True, True]])
                allowed = torch.ones((2, 1, q.size(-2), k.size(-2)), dtype=torch.bool)
                if causal:
                    allowed &= torch.ones(4, 4, dtype=torch.bool).tril()
                if use_padding:
                    allowed &= ~padding[:, None, None, :]
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
                actual = sdpa(q, k, v, causal=causal, key_padding_mask=padding if use_padding else None)
                self.assertEqual(actual.shape, q.shape)
                torch.testing.assert_close(actual, expected)

    def test_fully_masked_gradients_are_finite(self):
        tensors = [torch.randn(2, 2, 3, 4, requires_grad=True) for _ in range(3)]
        mask = torch.tensor([[True, True, True], [True, False, False]])
        output = sdpa(*tensors, causal=True, key_padding_mask=mask)
        torch.testing.assert_close(output[0], torch.zeros_like(output[0]))
        torch.testing.assert_close(output[1, :, :1], torch.zeros_like(output[1, :, :1]))
        output.square().sum().backward()
        for tensor in tensors:
            self.assertTrue(tensor.grad.isfinite().all())
            torch.testing.assert_close(tensor.grad[0], torch.zeros_like(tensor.grad[0]))

    def test_fp16_large_finite_dot_products(self):
        q = torch.tensor([[[[1_000., 1_000.]]]], dtype=torch.float16)
        k = torch.tensor([[[[1_000., 1_000.], [-1_000., -1_000.]]]], dtype=torch.float16)
        v = torch.tensor([[[[1., 2.], [4., 5.]]]], dtype=torch.float16)
        torch.testing.assert_close(sdpa(q, k, v), v[:, :, :1, :])


if __name__ == "__main__":
    unittest.main()
