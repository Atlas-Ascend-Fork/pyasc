# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the standalone sampler without loading model weights."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch_npu") is not None, "requires torch_npu and an Ascend NPU")
class Sampling(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch
        import torch_npu  # noqa: F401  # Register the NPU device.

        if not torch.npu.is_available():
            raise unittest.SkipTest("requires an Ascend NPU")
        values = torch.arange(151936, dtype=torch.float32)
        cls.logits = torch.stack([values, values.flip(0)]).to("npu:0")

    def test_greedy_and_top_one(self):
        from qwen3_14b.kernels.sampling import TopKSampler, greedy

        expected = [151935, 0]
        self.assertEqual(greedy(self.logits).tolist(), expected)
        self.assertEqual(TopKSampler(k=1).select(self.logits)[:, 0].tolist(), expected)

    def test_top_k_replay(self):
        from qwen3_14b.kernels.sampling import TopKSampler

        first = TopKSampler(k=32, seed=19, temperature=5.0)
        second = TopKSampler(k=32, seed=19, temperature=5.0)
        for _ in range(2):
            picked = first.select(self.logits)[:, 0].tolist()
            self.assertEqual(picked, second.select(self.logits)[:, 0].tolist())
            rows = first.records[-1]["candidates"].tolist()
            self.assertEqual(rows, [list(range(151935, 151903, -1)), list(range(32))])
            for token, candidates in zip(picked, rows):
                self.assertIn(token, candidates)

    def test_invalid_parameters(self):
        from qwen3_14b.kernels.sampling import TopKSampler

        for args in ({"k": 0}, {"k": 33}, {"temperature": 0}, {"temperature": float("nan")}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TopKSampler(**args)


if __name__ == "__main__":
    unittest.main()
