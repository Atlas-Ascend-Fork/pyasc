# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side regressions for the public page, service and command-line contracts."""
import json
import unittest
from unittest.mock import patch

from qwen3_14b import __main__ as cli
from qwen3_14b.model.pages import KVPagePool, windows
from qwen3_14b.vllm_plugin.serve import command


class Contracts(unittest.TestCase):

    def test_page_ownership(self):
        pool = KVPagePool(3)
        with self.assertRaisesRegex(RuntimeError, 'cancel'):
            with pool.reserve([129]) as (left, ):
                with pool.reserve([128]) as (right, ):
                    self.assertFalse(set(left).intersection(right))
                    with self.assertRaises(MemoryError):
                        with pool.reserve([1]):
                            self.fail("overcommitted page pool")
                    raise RuntimeError('cancel')
        with pool.reserve([384]) as (pages, ):
            self.assertEqual(sorted(pages), [0, 1, 2])

    def test_nonidentity_page_crossing(self):
        window, = windows([126], [4], [[1, 0]], 2, 130)
        self.assertEqual(window.slots, [254, 255, 0, 1])
        for pages in ([[1]], [[1, 1]], [[1, 2]]):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                windows([126], [4], pages, 2, 130)

    def test_chunked_prompt_tail(self):
        tail, = windows([128], [1], [[1, 0]], 2, 130, prompt_lengths=[129])
        self.assertEqual((tail.logical_rows, tail.row_offset, tail.slots), (129, 128, [0]))

    def test_service_command(self):
        args = command("checkpoint", ["--max-model-len", "2048", "--port", "8000"])
        self.assertEqual(args.count("--max-model-len"), 1)
        self.assertIn("--async-scheduling", args)
        self.assertIn("qwen3_14b.vllm_plugin.streaming.TokenStreamMiddleware", args)
        overrides = json.loads(args[args.index("--hf-overrides") + 1])
        self.assertEqual(overrides["architectures"], ["PyAscQwen3ForCausalLM"])
        sync = command("checkpoint", ["--no-async-scheduling"])
        self.assertNotIn("--async-scheduling", sync)
        self.assertIn("qwen3_14b.vllm_plugin.scheduler.CommittedPromptScheduler", sync)

    def test_invalid_arguments_before_loading_weights(self):
        for options in (["--prompt-ids", "1,,3"], ["--prompt-ids",
                                                   "151936"], ["--prompt-ids", "1", "--max-context",
                                                               "2"], ["--prompt", "a", "--prompt-ids", "1"]):
            with self.subTest(options=options), patch("sys.argv", ["qwen3_14b", "model", *options]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as failure:
                cli.main()
            self.assertEqual(failure.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
