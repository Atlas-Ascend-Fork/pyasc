# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise serving dispatch with CPU and meta tensors and no accelerator runtime."""

import ast
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace as State

import numpy as np
import pytest
import torch

import kernels
from adapters.vllm_plugin import VERIFY_BUCKETS
from adapters.vllm_plugin.serve import serve_command
from adapters.vllm_plugin.fast_spec_step import enabled, install_fast_spec_step
from adapters.vllm_plugin.spec_policy import baseline_drafts, policy_name

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "adapters.vllm_plugin."
VERIFY = (64, 96, 128, 160, 192, 256)
STAGE3 = dict(PYASC_FLASH_VERIFY="det_splitk", PYASC_FLASH_VERIFY_CHUNK_PAGES="32", PYASC_P6_QKV="1",
              PYASC_P6_SWIGLU="1", PYASC_P6_NORM="1", PYASC_P6_HEAD="1", PYASC_P8_VERIFY_CLEAN="1",
              PYASC_P8_VERIFY_GEMM="160")
SPEC_ENV = dict(PYASC_SPEC_POLICY="bucket_pack", PYASC_DRAFT_GQA_RATIO="2", PYASC_DRAFT_ROCKET="1",
                PYASC_SPEC_FAST_LOOP="1")
SPEC_CONFIG = dict(pyasc_fast_verify_inputs=True, pyasc_incremental_ngram=True, pyasc_in_graph_head_max_bucket=256,
                   pyasc_in_graph_commit=True)

# P0 36-layer cold weights, starting from token-major attention output.
# Each value pins the GEMM input layout, tile M, tile N and L1 K depth.
O_TILES = {
    64: ("nd", 128, 256, 128),
    96: ("nd", 128, 256, 128),
    128: ("nd", 128, 256, 128),
    192: ("panel", 192, 128, 256),  # verify_m192
    256: ("panel", 256, 128, 64),  # A2
    1024: ("nd", 128, 256, 256),
    3136: ("nd", 128, 256, 256),
    4096: ("nd", 128, 256, 256),
    4608: ("nd", 128, 256, 256),
}


def load(patch, name):
    """Load a private copy so import-time choices cannot leak across A/B runs."""
    path = ROOT.joinpath(*name.split("."))
    spec = spec_from_file_location(name, path / "__init__.py" if path.is_dir() else path.with_suffix(".py"))
    module = module_from_spec(spec)
    patch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def launch_options(speculative, *extra, env=None):
    args = ["model", *extra]
    if speculative:
        args += ["--speculative-config", '{"method":"ngram"}']
    cmd, _ = serve_command(args, [], environ=env)
    assert "--pyasc-preset" not in cmd
    scheduler = cmd[cmd.index("--scheduler-cls") + 1]
    assert scheduler.endswith(".QwenSpecScheduler" if speculative else ".WholePromptScheduler")
    return tuple(json.loads(cmd[cmd.index(flag) + 1]) for flag in ("--additional-config", "--compilation-config"))


@pytest.mark.parametrize("speculative", [False, True])
def test_launch_defaults_and_individual_overrides(monkeypatch, speculative):
    for key in (*SPEC_ENV, "PYASC_SPEC_ADAPTIVE", "PYASC_SPEC_BUCKET_PACK"):
        monkeypatch.delenv(key, raising=False)
    env = {}
    options, base = launch_options(speculative, "--pyasc-preset", "baseline", env=env)
    assert not env and policy_name(options) == "baseline" and "pyasc_pure_ttft_policy" not in options
    for args, rollback in [((), "baseline"), (("--pyasc-preset", "baseline"), "wave1")]:
        rollback_env = {"PYASC_PRESET": rollback}
        assert launch_options(speculative, *args, env=rollback_env) == (options, base)
        assert rollback_env == {"PYASC_PRESET": rollback}
    assert not env and not enabled(options)
    assert SPEC_CONFIG.keys().isdisjoint(options)
    if speculative:
        base_proposer = proposer_class(monkeypatch)(State(additional_config=options), None)
        assert base_proposer.policy == "baseline" and not base_proposer.indexed
    options, graph = launch_options(speculative, env=env)
    explicit_env = {"PYASC_PRESET": "baseline"}
    assert launch_options(speculative, "--pyasc-preset", "wave1", env=explicit_env) == (options, graph)
    assert explicit_env == {**env, "PYASC_PRESET": "baseline"}
    assert graph == base
    assert env["PYASC_PREFILL_ATTN"] == "paged_auto" and env["PYASC_PREFILL_GEMM"] == "opt"
    assert STAGE3.items() <= env.items() and env["PYASC_FLASH_DECODE_SPLITS"] == "1"
    assert {"PYASC_P6_PREFILL_O", "PYASC_P6_VERIFY_O"}.isdisjoint(env)
    if speculative:
        assert SPEC_ENV.items() <= env.items() and SPEC_CONFIG.items() <= options.items()
        assert env["PYASC_SPEC_POLICY"] == "bucket_pack" and "pyasc_pure_ttft_policy" not in options
    else:
        assert options["pyasc_pure_ttft_policy"] == "balanced" and "PYASC_SPEC_POLICY" not in env
        assert SPEC_ENV.keys().isdisjoint(env) and SPEC_CONFIG.keys().isdisjoint(options)
    env = {"PYASC_PREFILL_ATTN": "baseline", "PYASC_FLASH_VERIFY": "baseline", "PYASC_SPEC_POLICY": "adaptive"}
    explicit = {"pyasc_pure_ttft_policy": "default", "pyasc_spec_policy": "baseline"}
    options, graph = launch_options(speculative, "--pyasc-preset", "wave1", "--additional-config", json.dumps(explicit),
                                    env=env)
    assert env["PYASC_PREFILL_ATTN"] == env["PYASC_FLASH_VERIFY"] == "baseline"
    assert env["PYASC_PREFILL_GEMM"] == "opt" and env["PYASC_SPEC_POLICY"] == "adaptive"
    assert "pyasc_qwen3::attention_o" in graph["splitting_ops"]
    monkeypatch.setenv("PYASC_SPEC_POLICY", env["PYASC_SPEC_POLICY"])
    assert policy_name({}) == "adaptive" and policy_name(options) == "baseline"
    assert options["pyasc_pure_ttft_policy"] == "default"
    env = {"PYASC_PREFILL_GEMM": "baseline"}
    launch_options(speculative, "--pyasc-preset", "wave1", env=env)
    assert env["PYASC_PREFILL_GEMM"] == "baseline" and "PYASC_P8_VERIFY_GEMM" not in env
    env = dict.fromkeys(STAGE3, "0")
    env.update(PYASC_FLASH_VERIFY="v2", PYASC_FLASH_VERIFY_CHUNK_PAGES="8")
    before = env.copy()
    launch_options(speculative, "--pyasc-preset", "wave1", env=env)
    assert before.items() <= env.items()


def test_only_readme_at_example_root():
    assert [file.name for file in ROOT.iterdir() if file.is_file() and file.suffix.lower() == ".md"] == ["README.md"]


def test_invalid_preset_fails_before_launch():
    with pytest.raises(SystemExit):
        launch_options(False, env={"PYASC_PRESET": "typo"})


def test_wave1_explicit_spec_overrides(monkeypatch):
    env = dict(PYASC_DRAFT_ROCKET="0", PYASC_SPEC_POLICY="baseline", PYASC_SPEC_FAST_LOOP="0")
    explicit = dict(pyasc_fast_verify_inputs=False, pyasc_incremental_ngram=False, pyasc_in_graph_head_max_bucket=0,
                    pyasc_in_graph_commit=False)
    original = env.copy()
    options, _ = launch_options(True, "--pyasc-preset", "wave1", "--additional-config", json.dumps(explicit), env=env)
    assert original.items() <= env.items() and explicit.items() <= options.items()
    assert env["PYASC_DRAFT_GQA_RATIO"] == "2"
    monkeypatch.setenv("PYASC_SPEC_FAST_LOOP", "1")
    options, _ = launch_options(True, "--pyasc-preset", "wave1", "--additional-config",
                                '{"pyasc_fast_spec_step": false}', env={})
    assert not enabled(options)


def test_pure_and_spec_policies_can_coexist(monkeypatch):

    class Async:

        def __init__(self, options):
            self.vllm_config = State(additional_config=options)
            self.cache_config = State(enable_prefix_caching=False)
            self.scheduler_config = State(max_num_seqs=32)
            self.running = []
            self.waiting = [
                State(num_computed_tokens=0, has_encoder_inputs=False, num_output_tokens=0, num_prompt_tokens=1024)
            ] * 4

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.async_scheduler", State(AsyncScheduler=Async))
    scheduler = load(monkeypatch, PLUGIN + "whole_prompt_scheduler").WholePromptScheduler
    monkeypatch.setenv("PYASC_SPEC_POLICY", "bucket_pack")
    both = ["--additional-config", '{"pyasc_pure_ttft_policy":"balanced"}']
    pure, _ = launch_options(False, *both, env={})
    spec, _ = launch_options(True, *both, env={})
    assert scheduler(pure)._whole_prompt_budget(4608) == 1024
    assert scheduler({})._whole_prompt_budget(4608) == 4608
    assert policy_name(spec) == "bucket_pack" and spec["pyasc_adaptive_drafts"]


@dataclass
class Context:
    attn_metadata: dict
    no_compile_layers: dict
    skip_compiled: bool = False


class DeviceTag(str):
    # The mocked accelerator launches use PyTorch storage on CPU or meta.
    type = "npu"


def serving(patch, rows, prefix, *, attention="paged_auto", gemm="opt", batch=1, verify_stops=None, verify_config=None,
            exercise=None, syncs=None, layer_idx=None):
    """Run graph selection, adapter, attention, O projection and actual kernel wrappers."""
    for name, value in (("PYASC_PREFILL_ATTN", attention), ("PYASC_PREFILL_GEMM", gemm)):
        if value is None:
            patch.delenv(name, raising=False)
        else:
            patch.setenv(name, value)
    patch.delenv("PYASC_FFN_L0_SUBTILE_PIPE", raising=False)
    load(patch, "adapters.vllm_plugin")
    patch.setattr(kernels, "p6", load(patch, "kernels.p6"), raising=False)
    load(patch, "kernels.gemm.verify_plan")
    events = []
    contexts = []
    capturing = False

    @contextmanager
    def graph(*args, **kwargs):
        nonlocal capturing
        capturing = True
        try:
            yield
        finally:
            capturing = False

    @contextmanager
    def override(ctx):
        contexts.append(ctx)
        try:
            yield
        finally:
            contexts.pop()

    def stub(name, **values):
        module = State(**values)
        patch.setitem(sys.modules, name, module)
        return module

    class Kernel:

        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):

            def launch(*args):
                inputs = inspect.signature(self.fn).bind(*args).arguments
                events.append((self.fn.__name__, inputs))

            return launch

    def custom_op(fn):
        fn.register_fake = lambda fake: fake
        return fn

    def prepare(x, *args, dense_rows=0, query_only=False, query_out=None, gqa_ratio=4):
        if attention in ("paged_v2", "paged_v3", "paged_auto") and not verify_stops and not exercise:
            assert query_only and (query_out is not None) == (bool(dense_rows) and not capturing)
        if not dense_rows:
            return x.new_empty((len(x), 8 * gqa_ratio, 128))
        requests = len(x) // dense_rows
        q = query_out if query_out is not None else x.new_empty((requests * 8 * gqa_ratio, dense_rows, 128))
        if query_only:
            return q
        kv = q.new_empty((requests * 8, dense_rows, 128))
        return q, kv, kv

    class Model:

        def forward(self, *args):
            return self.model.forward(*args)

    patch.setattr(torch.library, "custom_op", lambda *a, **kw: custom_op)

    def synchronize():
        assert not capturing
        if syncs is not None:
            syncs.append(events[-1][0])

    patch.setattr(
        torch, "npu",
        State(current_stream=lambda: State(npu_stream=1, synchronize=synchronize),
              is_current_stream_capturing=lambda: capturing, NPUGraph=State, graph_pool_handle=object, graph=graph),
        raising=False)
    config = stub("asc.runtime.config", KernelType=State(AIC_ONLY=1, AIV_ONLY=2, MIX_AIC_1_2=3))
    stub("asc", runtime=stub("asc.runtime", config=config), GlobalAddress=int, ConstExpr=list,
         jit=lambda fn=None, **kw: fn or Kernel)
    stub("asc.runtime.launcher", torch_npu_graph_capture=nullcontext, torch_npu_launch_batch=lambda **kw: nullcontext())
    stub("vllm.forward_context", get_forward_context=lambda: contexts[-1], override_forward_context=override)
    stub("vllm.model_executor.models.qwen3", Qwen3ForCausalLM=Model)
    stub("vllm_ascend", ops=stub("vllm_ascend.ops"))
    stub("vllm_ascend.attention.attention_v1", AscendAttentionBackend=object)
    stub("kernels.activation.fused_swiglu", fused_swiglu=None)
    stub("kernels.embedding", embedding=None)
    stub("kernels.norm_rope.fused_add_rmsnorm", fused_add_rmsnorm=None, supports_packed_norm=None)
    stub("kernels.norm_rope.fused_qknorm_rope_kv", prepare_qkv=prepare)
    stub("kernels.attention.decode_paged_attn", paged_attention=None)
    stub("kernels.attention.split_decode", split_decode=None)
    stub("models.qwen3_8b.decode_fwd", cube_splits=None, decode_attention=None)
    stub("kernels.gemm.decode_gemv", decode_matmul=None)
    stub("kernels.gemm.prefill_matmul", prefill_matmul=None, tiled_projection=None)
    stub("kernels.gemm.macro", macro=None)
    stub("kernels.gemm.pack_cube", pack_zz=None)
    load(patch, "kernels.gemm.raw_decode")
    raw = load(patch, "kernels.gemm.raw_prefill_mm")

    def bind_device(launch):
        # Keep the real shape, stride and launch checks for CPU/meta tensors.
        def wrapped(*args, **kwargs):
            with patch.context() as tag:
                tag.setattr(torch.Tensor, "device", DeviceTag("meta"))
                return launch(*args, **kwargs)

        return wrapped

    p6 = load(patch, "kernels.gemm.lm_head_opt")
    p8 = load(patch, "kernels.gemm.verify_hbm_opt")
    raw.lm_head_active = bind_device(raw.lm_head_active)
    p6.lm_head_opt = bind_device(p6.lm_head_opt)
    p8.verify_hbm = bind_device(p8.verify_hbm)
    stub(PLUGIN + "oot_ops", Qwen3SiluAndMul=None, PyAscLinearMethod=None, PyAscPanelMethod=None,
         PyAscPanelHeadMethod=None)
    stub("kernels.topk_sampling", sample_top32=None)
    load(patch, "kernels.sampling")
    load(patch, "kernels.verified_sampling")
    stub(PLUGIN + "lookahead", single_row_hidden=None)
    verifier = load(patch, PLUGIN + "verification_graph")

    package = load(patch, "kernels.attention")
    load(patch, "kernels.vector_reduce")
    for mod in ("cube_decode", "flash_verify", "flash_verify_opt", "raw_prefill_tiles", "cube_prefill",
                "raw_prefill_tiles_opt", "cube_prefill_opt", "raw_prefill_pair", "cube_prefill_v2", "paged_prefill",
                "cube_prefill_v3"):
        setattr(package, mod, load(patch, "kernels.attention." + mod))
    load(patch, "models.qwen3_8b.prefill_fwd")
    load(patch, "kernels.gemm.pack_activation_panels")
    load(patch, "kernels.gemm.direct_prefill")
    opt = load(patch, "kernels.gemm.prefill_opt")
    tiles = load(patch, "kernels.gemm.serving_tiles")
    assert tiles.uses_nz_attention(rows) == (attention == "baseline" and gemm == "opt" and rows in (1024, 3136))
    ops = load(patch, PLUGIN + "torch_ops")
    backend = load(patch, PLUGIN + "attention_backend")
    load(patch, PLUGIN + "prefill_graph")
    load(patch, PLUGIN + "ragged_graph")
    adapter = load(patch, PLUGIN + "qwen3_adapter")

    def project(kernel, x, w, packed_output, tm, tn, group, panel, nz, chunks, *rest):
        assert kernel is opt.l1_nd_pingpong_kernel and not packed_output and group == 4
        assert not (panel and nz)
        assert x.is_contiguous() and x.shape == (rows, 4096) and x.dtype == torch.bfloat16
        layout = "panel" if panel else "nz" if nz else "nd"
        events.append(("O", (x, layout, tm, tn, chunks * 64)))
        return x.new_empty(x.shape)

    opt._launch = project
    # VerificationGraphs stages live descriptor contents via a CPU tensor's NumPy view.
    device = "cpu" if verify_stops or exercise else "meta"
    weight = torch.empty(4096, 4096, dtype=torch.bfloat16, device=device)

    class Output:

        def __call__(self, x):
            return ops.dsl_projection(x, self.weight), None

    output = Output()
    output.weight = weight
    layer = State(layer_name="layer", pyasc_layer_idx=layer_idx, get_attn_backend=lambda: backend.PyAscAttentionBackend,
                  kv_cache=weight.new_empty((2, len(verify_stops) if verify_stops else 320, 128, 8, 128)))
    attn = State(qkv_proj=lambda x: (x.new_empty((len(x), 6144)), None), o_proj=output, attn=layer,
                 q_norm=State(weight=None), k_norm=State(weight=None), rotary_emb=State(cos_sin_cache=None))

    def forward(ids, positions, *_):
        return adapter.attention_forward(attn, positions, weight.new_empty((len(ids), 4096)))

    ids = torch.zeros(rows, device=device, dtype=torch.int32)
    count = rows // batch
    meta = State(num_actual_tokens=rows, slot_mapping=ids, block_tables=ids.new_empty(
        (batch, 320)), max_query_len=count, num_prefills=batch, num_decodes=0, num_decode_tokens=0,
                 actual_seq_lengths_q=list(range(count, rows + 1, count)), seq_lens_list=[prefix + count] * batch)
    model = object.__new__(adapter.PyAscQwen3ForCausalLM)
    model.model = State(forward=forward)
    model.prefill_graphs = adapter.PrefillGraphs(speculative=bool(verify_stops))
    model.ragged_graphs = adapter.RaggedGraphs()
    with override(Context({"layer": meta}, {"layer": layer})):
        if exercise is not None:
            return exercise(model, meta, verifier, events)
        if verify_stops:
            meta.num_prefills = 0
            meta.actual_seq_lengths_q = verify_stops
            meta.block_tables = ids.new_zeros((len(verify_stops), 320))
            runner = State(get_model=lambda: model, _model_forward=None, vllm_config=verify_config,
                           input_batch=State(num_reqs=len(verify_stops)))
            graphs = verifier.VerificationGraphs(runner)
            assert graphs.replay(rows, ids, ids).shape == (rows, 4096)
            groups = verifier.pack_verify_groups(verify_stops, rows)
            launch = events[0][1]
            assert launch.get("meta_addr", launch.get("meta")).tolist() == groups[:4]
            assert launch.get("desc_addr", launch.get("desc"))[:groups[0]].flatten().tolist() == groups[4:]
        else:
            assert model.forward(ids, ids).shape == (rows, 4096)
    return events


def assert_o_dispatch(rows, events, attention, runs):
    """Check every launch and trace O's input back through any required pack."""
    packed = rows == 160 or O_TILES[rows][0] == "panel"
    path = [attention, "rows_to_panels", "O"] if packed else [attention, "O"]
    if rows == 160:
        path[-1] = "verify_kernel"
    if events[0][1].get("chunk_pages", 0):
        path.insert(1, "merge_chunks_kernel")
    assert [name for name, _ in events] == path * runs
    launches = []
    for start in range(0, len(events), len(path)):
        (_, launch), *packs, (_, projection) = events[start:start + len(path)]
        if rows == 160:
            assert (projection["m"], projection["n"], projection["k"]) == (160, 4096, 4096)
            assert projection["panel_input"] and not projection["nz_output"] and projection["step"] == 64
            x = projection["a"]
        else:
            assert projection[1:] == O_TILES[rows]
            x = projection[0]
        if launch.get("chunk_pages", 0):
            merge = packs.pop(0)[1]
            assert merge["output"] is launch["output"] and merge["chunk_pages"] == 32
        if packed:
            pack = packs[0][1]
            assert pack["y"] is x and pack["x"] is not x
            x = pack["x"]
        launches.append((launch, x))
    return launches


@pytest.mark.parametrize("rows,prefix",
                         [(m, prefix)
                          for m in O_TILES
                          for prefix in (0, min(36864, 40960 - m))] + [(4096, prefix)
                                                                       for prefix in range(4096, 36864, 4096)])
def test_paged_v2_to_o(monkeypatch, rows, prefix):
    events = serving(monkeypatch, rows, prefix, attention="paged_v2")
    # A graph miss executes once eagerly and once during capture.
    name = "paired_kernel" if rows % 64 == 0 else "prefill_v2_kernel"
    runs = 2 if not prefix and rows in (128, 256, 1024, 4096) else 1
    for launch, x in assert_o_dispatch(rows, events, name, runs):
        assert launch["prefix"] == prefix and launch["length"] == prefix + rows
        assert launch["k"].shape[1:] == (8, 8, 128, 16)
        if rows % 64 == 0:
            assert launch["output"].shape == (rows, 32, 128)
            assert launch["output"]._base is x
        else:
            # V2 trims a padded 128-row scratch tile back to 96 live rows.
            assert launch["paged"] and launch["output"].shape == (1, 128, 32, 128)


@pytest.mark.parametrize("count,prefix,batch,kernel", [
    (1024, 0, 1, "paired_kernel"),
    (1024, 1024, 1, "paired_kernel"),
    (1024, 1152, 1, "prefill_v3_kernel"),
    (1024, 0, 4, "paired_kernel"),
    (3136, 36864, 1, "prefill_v3_kernel"),
    (4608, 0, 1, "prefill_v3_kernel"),
    (4608, 32256, 1, "prefill_v3_kernel"),
] + [(4096, prefix, 1, "prefill_v3_kernel") for prefix in range(0, 40960, 4096)])
def test_wave1_paged_auto_to_o(monkeypatch, count, prefix, batch, kernel):
    env = {}
    launch_options(False, "--pyasc-preset", "wave1", env=env)
    rows = batch * count
    syncs = []
    events = serving(monkeypatch, rows, prefix, batch=batch, syncs=syncs, attention=env["PYASC_PREFILL_ATTN"],
                     gemm=env["PYASC_PREFILL_GEMM"])
    assert syncs == ([kernel] if prefix + count > 4096 else [])
    # A graph miss runs eagerly and during capture. Long prefixes bypass capture.
    runs = 2 if prefix <= 3072 and rows <= 4096 else 1
    for launch, x in assert_o_dispatch(rows, events, kernel, runs):
        assert launch["prefix"] == prefix and launch["length"] == prefix + count
        assert launch["k"].shape[1:] == (8, 8, 128, 16)
        assert launch["output"].shape == (rows, 32, 128)
        assert launch["output"]._base is x
        assert O_TILES[rows] == ("nd", 128, 256, 256)
        if kernel == "prefill_v3_kernel":
            assert launch["packed"] and not launch["half"] and not launch["isolated"]


@pytest.mark.parametrize("layer_idx", [0, 2, 3, 4, 35])
def test_long_paged_sync_cadence(monkeypatch, layer_idx):
    syncs = []
    serving(monkeypatch, 4608, 0, layer_idx=layer_idx, syncs=syncs)
    assert syncs == (["prefill_v3_kernel"] if layer_idx in (3, 35) else [])


@pytest.mark.parametrize("widths", [(1, 17, 3, 32), (1, 1, 1)])
def test_eager_mixed_verify_uses_request_tables_and_one_workspace(monkeypatch, widths):
    wave1(monkeypatch)

    def exercise(model, meta, verifier, events):
        backend = sys.modules[PLUGIN + "attention_backend"].PyAscAttentionBackend
        d, owners = sum(widths), len(widths)
        # A resumed prompt and a second, unaligned prompt cannot share a
        # fresh-prompt graph. They follow the whole verifier prefix.
        stops = np.cumsum([*widths, 731, 845]).tolist()
        meta.num_prefills, meta.num_decodes, meta.num_decode_tokens = 2, owners, d
        meta.num_actual_tokens = stops[-1]
        meta.max_query_len, meta.actual_seq_lengths_q = 845, stops
        meta.seq_lens_list = [930] * owners + [859, 845]
        meta.block_tables = torch.arange(owners + 2, dtype=torch.int32)[:, None].repeat(1, 320)
        meta.slot_mapping = torch.arange(stops[-1])
        packed = torch.empty(stops[-1], 6144, dtype=torch.bfloat16)
        cache = packed.new_empty((2, 1, 128, 8, 128))
        out = packed.new_empty((len(packed), 4096))
        for _ in range(2):
            backend.forward_packed(packed, meta.slot_mapping, None, None, None, cache, meta, out, speculative=True)
        assert [name for name, _ in events
                ] == ["flash_verify_opt_kernel", "merge_chunks_kernel", "prefill_v2_kernel", "prefill_v2_kernel"] * 2
        launch = events[0][1]
        assert launch["rows"] == d and launch["grouped"] and launch["chunk_pages"] == 32
        assert launch["score_addr"] is events[4][1]["score_addr"]
        assert launch["desc_addr"] is events[4][1]["desc_addr"]
        assert launch["desc_addr"].flatten().tolist() == verifier.pack_verify_groups(stops[:owners], d)[4:]
        assert [(args["table"][0, 0].item(), args["length"]) for _, args in events[2:4]] == [(owners, 859),
                                                                                             (owners + 1, 845)]

    serving(monkeypatch, 1024, 0, exercise=exercise)


def test_paged_auto_padded_graph_separates_live_slots_and_exact_bucket(monkeypatch):
    wave1(monkeypatch)

    def exercise(model, meta, verifier, events):
        api = sys.modules[PLUGIN + "prefill_graph"]
        graphs = api.PrefillGraphs(speculative=True, fast_verify=True)
        captures = []

        def record(ids, pos, *_):
            fixed = api.get_forward_context().attn_metadata["layer"]
            captures.append(fixed)
            return ids[:, None]

        for prompt, widths in [(731, [17, 3]), (690, [1, 31, 2]), (1024, [20])]:
            owners, d = len(widths), sum(widths)
            ids = torch.arange(d + prompt, dtype=torch.int32)
            meta.num_prefills, meta.num_decodes, meta.num_decode_tokens = 1, owners, d
            meta.num_actual_tokens, meta.max_query_len = len(ids), prompt
            meta.actual_seq_lengths_q = np.cumsum([*widths, prompt]).tolist()
            meta.seq_lens_list = [900] * owners + [prompt]
            meta.block_tables = torch.arange(owners + 1, dtype=torch.int32)[:, None].expand(-1, 320)
            meta.slot_mapping = ids + 10
            result = graphs.run(State(forward=record), ids, ids)
            assert torch.equal(result.flatten(), ids)
            fixed = captures[-1]
            assert fixed.pyasc_dense_tail == (prompt < 1024)
            assert fixed.max_query_len == 1024 and fixed.num_decode_tokens == 64
            assert fixed.slot_mapping[d:64].eq(-1).all() and fixed.slot_mapping[64 + prompt:].eq(-1).all()
            assert torch.equal(fixed.slot_mapping[64:64 + prompt], meta.slot_mapping[d:])
            desc, header = fixed.pyasc_decode_groups
            assert desc[:header[0]].flatten().tolist() == verifier.pack_verify_groups(
                meta.actual_seq_lengths_q[:-1], 64)[4:]
            for graph, _, _ in graphs.entries.values():
                graph.replay = lambda: None
        assert len(graphs.entries) == 2 and len(captures) == 4
        meta.max_query_len = 731
        meta.num_actual_tokens = meta.actual_seq_lengths_q[-1] = d + 731
        meta.seq_lens_list[-1] = 731 + 128
        assert graphs.run(State(forward=record), ids, ids) is None

    serving(monkeypatch, 1024, 0, exercise=exercise)


def test_warm_verifier_and_mixed_graphs_share_one_det_workspace(monkeypatch):
    options = wave1(monkeypatch)

    def exercise(model, meta, verifier, events):
        cfg = State(additional_config=options, model_config=State(max_model_len=40960),
                    scheduler_config=State(max_num_batched_tokens=4608,
                                           max_num_seqs=32), speculative_config=State(num_speculative_tokens=63))
        captured = []

        def record(ids, positions, *_):
            fixed = verifier.get_forward_context().attn_metadata["layer"]
            if fixed.num_decode_tokens:
                captured.append((fixed.num_prefills, fixed.pyasc_verify_workspace))
            return ids[:, None]

        def dummy(rows, **kwargs):
            ids = torch.zeros(rows, dtype=torch.int32)
            meta.num_actual_tokens = meta.num_decode_tokens = rows
            meta.num_prefills, meta.num_decodes = 0, 1
            meta.actual_seq_lengths_q, meta.slot_mapping = [rows], ids
            graphs.replay(rows, ids, ids)

        model.model.forward = record
        monkeypatch.setattr(torch.npu, "NPUGraph", lambda: State(replay=lambda: None))
        verifier.single_row_hidden = lambda model, ids, pos, fixed: model.forward(ids, pos)
        runner = State(get_model=lambda: model, _model_forward=None, vllm_config=cfg, _dummy_run=dummy,
                       input_batch=State(num_reqs=1))
        graphs = verifier.VerificationGraphs(runner)
        graphs.warmup()
        assert {p for p, _ in captured} == {0, 1}
        assert {ws.rows for _, ws in captured} == set(graphs.buckets)
        for attr in ("scores", "probs", "partial", "state"):
            assert len({getattr(ws, attr).data_ptr() for _, ws in captured}) == 1

    serving(monkeypatch, 1, 0, verify_stops=[1], exercise=exercise)


@pytest.mark.parametrize("mode,rows,kernel", [
    ("paged_v2", 4096, "paired_kernel"),
    ("paged_v3", 1024, "prefill_v3_kernel"),
])
def test_wave1_paged_overrides(monkeypatch, mode, rows, kernel):
    env = {"PYASC_PREFILL_ATTN": mode}
    launch_options(False, "--pyasc-preset", "wave1", env=env)
    events = serving(monkeypatch, rows, 0, attention=env["PYASC_PREFILL_ATTN"], gemm=env["PYASC_PREFILL_GEMM"])
    for launch, x in assert_o_dispatch(rows, events, kernel, runs=2):
        assert launch["output"]._base is x


def proposer_class(monkeypatch):

    class Base:

        def __init__(self, cfg, runner):
            self.runner = runner
            self.min_n, self.max_n, self.k, self.max_model_len = 1, 4, 63, 40960

    monkeypatch.setitem(sys.modules, "vllm_ascend", State(ops=State()))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", State())
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils",
                        State(vllm_version_is=lambda v: v == "0.23.0", lmhead_tp_enable=lambda: False))
    monkeypatch.setitem(sys.modules, "vllm_ascend.spec_decode.ngram_proposer", State(AscendNgramProposer=Base))
    return load(monkeypatch, PLUGIN + "ngram").AdaptiveNgramProposer


@pytest.mark.parametrize("rows", VERIFY)
def test_wave1_bucket_pack_to_det_splitk_and_o(monkeypatch, rows):
    env = {}
    options, _ = launch_options(True, "--pyasc-preset", "wave1", env=env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    plugin = load(monkeypatch, "adapters.vllm_plugin")
    policy = load(monkeypatch, PLUGIN + "spec_policy")
    assert 160 not in VERIFY_BUCKETS and policy.VERIFY_BUCKETS == plugin.VERIFY_BUCKETS
    assert dict(policy._COSTS)[160] == policy.VERIFY_MS[160]
    cfg = State(additional_config=options, scheduler_config=State(max_num_batched_tokens=4608))
    proposer = proposer_class(monkeypatch)(cfg, None)
    # One unmatched sequence would push an otherwise full bucket up one size.
    count = rows // 32 + 1
    histories = np.ones((count, 64), dtype=np.int32)
    histories[-1] = np.arange(64)
    batch = count, range(count), [64] * count, histories
    assert count + sum(map(len, baseline_drafts(proposer, *batch))) == rows + 1
    drafts = proposer.batch_propose(*batch)
    assert proposer.policy == "bucket_pack" and rows in policy.VERIFY_BUCKETS
    stops = np.cumsum([1 + len(draft) for draft in drafts]).tolist()
    assert stops[-2:] == [rows - 1, rows]
    events = serving(monkeypatch, rows, 0, verify_stops=stops, verify_config=cfg, attention=env["PYASC_PREFILL_ATTN"],
                     gemm=env["PYASC_PREFILL_GEMM"])
    for launch, x in assert_o_dispatch(rows, events, "flash_verify_opt_kernel", runs=2):
        assert (launch["tile_pages"], launch["splits"], launch["tail_only"]) == (8, 10, False)
        assert launch["chunk_pages"] == 32 and launch["grouped"]
        assert launch["scheduled"] and launch["rows"] == rows
        assert launch["meta_addr"][1] == rows
        assert launch["desc_addr"][launch["meta_addr"][0] - 1].tolist() == [count - 1, rows - 1, 1, 0]
        assert launch["score_addr"] is events[0][1]["score_addr"]
        assert launch["output"]._base is x


@pytest.mark.parametrize("splits,mode", [(1, "fast")] + [(n, m) for n in (2, 4, 5) for m in ("fast", "ordered")])
def test_wave1_fixed_decode_and_opt_in_splitk(monkeypatch, splits, mode):
    env = {} if splits == 1 else dict(PYASC_FLASH_DECODE_SPLITS=str(splits), PYASC_FLASH_DECODE_SPLITK_MODE=mode)
    launch_options(False, "--pyasc-preset", "wave1", env=env)
    monkeypatch.delenv("PYASC_FLASH_DECODE_SPLITK_MODE", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    def exercise(model, meta, verifier, events):
        load(monkeypatch, "kernels.attention.flash_splitk")
        meta.num_prefills = 0
        meta.num_decodes = meta.num_decode_tokens = 1
        meta.block_tables.zero_()
        backend = sys.modules[PLUGIN + "attention_backend"]
        packed = torch.empty(1, 6144, dtype=torch.bfloat16)
        backend.attention(packed, torch.tensor([39999]), None, None, None, "layer", packed[:, :4096])
        if splits == 1:
            assert [name for name, _ in events] == ["flash_verify_opt_kernel", "merge_chunks_kernel"]
            assert not events[0][1]["grouped"] and events[0][1]["chunk_pages"] == 32
        else:
            expected = ["_split_fast", "_merge_fast"
                        ] if mode == "fast" else ["_split_kernel", "_split_kernel", "_merge"]
            assert [name for name, _ in events] == expected
            assert events[0][1]["splits"] == splits

    serving(monkeypatch, 1, 0, exercise=exercise)


@pytest.mark.parametrize("pages", [8, 16, 32])
def test_short_decode_replay_and_long_fallback(monkeypatch, pages):
    monkeypatch.setenv("PYASC_FLASH_VERIFY", "det_splitk")
    monkeypatch.setenv("PYASC_FLASH_VERIFY_CHUNK_PAGES", str(pages))

    def exercise(model, meta, verifier, events):
        warm = load(monkeypatch, PLUGIN + "warm_mixed")
        ids = torch.tensor([123], dtype=torch.int32)
        pos = torch.tensor([0])
        meta.num_prefills = 0
        meta.num_decodes = meta.num_decode_tokens = 1
        meta.block_tables[0] = torch.arange(320)
        cfg = State(cache_config=State(block_size=128), model_config=State(max_model_len=40960),
                    scheduler_config=State(max_num_batched_tokens=4608, max_num_seqs=1))
        runner = State(get_model=lambda: model, vllm_config=cfg, _model_forward=lambda *a: "long")
        runner._dummy_run = lambda n, **kw: runner._model_forward(n, ids, pos)
        warm.warm_mixed_graphs(runner)
        short = runner._model_forward
        assert [name for name, _ in events].count("flash_verify_kernel") == 2
        assert short.table.shape == (1, pages) and short.slots.item() == -1
        replay = []
        short.graph.replay = lambda: replay.append(short.positions.item())
        for length in (1, pages * 128, pages * 128 + 1, 40000, 1024):
            meta.seq_lens_list = [length]
            pos.fill_(length - 1)
            meta.slot_mapping.fill_(length + 127)
            got = short(1, ids, pos)
            if length <= pages * 128:
                assert got is short.output and short.slots.item() == length + 127
                assert torch.equal(short.table, meta.block_tables[:, :pages])
            else:
                assert got == "long"
        meta.num_prefills = 1
        assert short(1, ids, pos) == "long"
        assert replay == [0, pages * 128 - 1, 1023]

    serving(monkeypatch, 1, 0, exercise=exercise)


def wave1(monkeypatch, **overrides):
    options, _ = launch_options(True, "--pyasc-preset", "wave1", env=overrides)
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    return options


@pytest.mark.parametrize("enabled", [False, True])
def test_warm_mixed_sampling_covers_dense_head_and_strided_commit(monkeypatch, enabled):
    wave1(monkeypatch, PYASC_P6_HEAD=str(int(enabled)), PYASC_P8_VERIFY_CLEAN=str(int(enabled)))

    def exercise(model, meta, verifier, events):
        warm = load(monkeypatch, PLUGIN + "warm_mixed")
        weight = torch.empty(151936, 4096, dtype=torch.bfloat16, device="meta")
        warm.warm_mixed_sampling(weight, 63)
        if not enabled:
            assert events == []
            return
        assert [args["tm"] for name, args in events if name == "head_kernel"] == list(range(64, 273, 16))
        assert [args["stride"] for name, args in events if name == "commit_rows"] == list(range(8, 65, 8))
        assert all(args["id_stride"] == 16 for name, args in events if name == "commit_rows")
        assert sum(name == "cube_wide_kernel" for name, _ in events) == 2

    serving(monkeypatch, 64, 0, exercise=exercise)


@pytest.mark.parametrize("enabled", [False, True])
def test_wave1_head_threshold_and_active_prefix(monkeypatch, enabled):
    wave1(monkeypatch, PYASC_P6_HEAD=str(int(enabled)))

    def exercise(model, meta, verifier, events):
        projection = sys.modules["kernels.gemm.serving_tiles"].projection
        weight = torch.empty(151936, 4096, dtype=torch.bfloat16, device="meta")
        for rows in (1, 8, 16, 48, 63, 64, 96, 128, 160, 192, 256, 512):
            hidden = weight.new_empty((rows, 4096))
            projection(hidden, weight)
            reuse = enabled and rows >= 64
            expected = "head_kernel" if reuse else ("direct_kernel" if rows <= 32 else "cube_wide_kernel")
            assert events[-1][0] == expected
            if reuse and rows > 256:
                assert events[-1][1]["tm"] == 272
            if rows > 32:
                header = hidden.new_empty(4, dtype=torch.int32)
                verifier.lm_head_active(hidden, weight, header)
                name, call = events[-1]
                assert name == ("active_head_kernel" if reuse else "_active_head_kernel")
                assert call["meta"] is header

    serving(monkeypatch, 64, 0, exercise=exercise)


def test_wave1_p6_target_and_native_draft_layouts(monkeypatch):
    wave1(monkeypatch)

    def exercise(model, meta, verifier, events):
        assert kernels.p6.QKV and kernels.p6.NORM and kernels.p6.SWIGLU
        qkv = load(monkeypatch, "kernels.norm_rope.fused_qknorm_rope_kv")
        norm = load(monkeypatch, "kernels.norm_rope.fused_add_rmsnorm")
        activation = load(monkeypatch, "kernels.activation.fused_swiglu")
        weight = torch.empty(128, dtype=torch.bfloat16, device="meta")
        kv = weight.new_empty((8, 8, 8, 128, 16))
        positions = weight.new_empty(1024, dtype=torch.int64)
        rope = weight.new_empty((1024, 128))
        with monkeypatch.context() as tag:
            tag.setattr(torch.Tensor, "device", DeviceTag("meta"))
            for ratio in (4, 2):
                x = weight.new_empty((1024, (ratio + 2) * 1024))
                q = weight.new_empty((8 * ratio, 1024, 128))
                assert qkv.prepare_qkv(x, weight, weight, rope, positions, positions, kv, kv, dense_rows=1024,
                                       query_only=True, query_out=q, gqa_ratio=ratio) is q
                name, call = events[-1]
                if ratio == 2:
                    assert name == "prepare_rows" and call["q_heads"] == 16
                else:
                    assert name == "prepare_group" and call["group"] == 4 and call["query_only"]
            for rows in (64, 96, 160, 1024, 4096):
                hidden = weight.new_empty((rows, 4096))
                norm.fused_add_rmsnorm(hidden, hidden, weight.new_empty(4096), packed_output=rows >= 128, panel=True)
                name, call = events[-1]
                assert name == "norm_group_kernel" and call["batch"] == 2 and call["panel"] and not call["nd"]
                activation.fused_swiglu(weight.new_empty((rows, 24576)), packed=True, panel_output=True)
                assert events[-1][0] == ("stream_swiglu" if rows % 64 == 0 else "panel_silu_kernel")
            activation.fused_swiglu(weight.new_empty((1024, 6144)))
            assert events[-1][0] == "swiglu_kernel"
            norm.fused_add_rmsnorm(weight.new_empty((1024, 1024)), None, weight.new_empty(1024))
            assert events[-1][0] == "add_norm_kernel"

    serving(monkeypatch, 1024, 0, exercise=exercise)


@pytest.mark.parametrize("mode", ["160", "0", "all"])
def test_wave1_verify_gemm_projection_scope(monkeypatch, mode):
    wave1(monkeypatch, PYASC_P8_VERIFY_GEMM=mode)

    def exercise(model, meta, verifier, events):
        plan = sys.modules["kernels.gemm.verify_plan"]
        tiles = sys.modules["kernels.gemm.serving_tiles"]
        direct = sys.modules["kernels.gemm.direct_prefill"]
        assert direct.PREFILL_GEMM == "opt"
        # Record the input contract at P0's entry. The tile tests exercise
        # its unmodified lookup table and the actual O projection separately.
        direct.direct_prefill = lambda *a, **kw: events.append(("panel", kw))
        tiles.projection = lambda *a, **kw: events.append(("nd", kw))
        for rows in (*VERIFY, 1024, 3136, 4096):
            use_p8 = rows in VERIFY and (mode == "all" or (mode == "160" and rows == 160))
            with plan.verify_scope(rows):
                for name, (n, k) in plan.SHAPES.items():
                    x = torch.empty(rows, k, dtype=torch.bfloat16, device="meta")
                    w = x.new_empty((n, k))
                    panel = name != "o" and tiles.uses_direct_prefill(rows)
                    tiled_output = name == "gate_up" and panel
                    events.clear()
                    tiles.serving_linear(x, w, panel_input=panel, packed_output=tiled_output)
                    if use_p8:
                        kind, args = events[-1]
                        assert kind == "verify_kernel" and args["nz_output"] == tiled_output
                        assert args["panel_input"] == (rows >= 128)
                        assert args["weight"] is w and args["m"] == rows
                        if name == "o" and rows >= 128:
                            assert events[0][0] == "rows_to_panels" and events[0][1]["y"] is args["a"]
                    else:
                        assert events[-1][0] == ("panel" if name != "o" else "nd")
            assert plan.verify_rows.get() == 0
            tiles.serving_linear(x, w, panel_input=True)
            assert events[-1][0] == "panel"

    serving(monkeypatch, 160, 0, exercise=exercise)


def test_wave1_160_normalization_to_four_projections(monkeypatch):
    wave1(monkeypatch)

    def exercise(model, meta, verifier, events):
        ops = sys.modules[PLUGIN + "torch_ops"]
        plan = sys.modules["kernels.gemm.verify_plan"]
        norm = load(monkeypatch, "kernels.norm_rope.fused_add_rmsnorm")
        ops.fused_add_rmsnorm = norm.fused_add_rmsnorm
        ops.supports_packed_norm = norm.supports_packed_norm
        ops.fused_swiglu = load(monkeypatch, "kernels.activation.fused_swiglu").fused_swiglu
        x = torch.empty(160, 4096, device="meta", dtype=torch.bfloat16)
        weights = {name: x.new_empty(shape) for name, shape in plan.SHAPES.items()}
        w = x.new_empty(4096)
        with plan.verify_scope(160), monkeypatch.context() as tag:
            tag.setattr(torch.Tensor, "device", DeviceTag("meta"))
            qkv = ops.dsl_projection(ops.input_norm(x, w, True), weights["qkv"], after_norm=True)
            o = ops.dsl_projection(x, weights["o"])
            normalized, _ = ops.add_norm(o, x, w, True, True)
            out = ops.dsl_mlp(normalized, weights["gate_up"], weights["down"])
        assert qkv.shape == (160, 6144) and out.shape == (160, 4096)
        assert [name for name, _ in events] == [
            "norm_group_kernel", "verify_kernel", "rows_to_panels", "verify_kernel", "norm_group_kernel",
            "verify_kernel", "panel_silu_kernel", "verify_kernel"
        ]
        projs = [args for name, args in events if name == "verify_kernel"]
        assert all(p["panel_input"] and p["m"] == 160 for p in projs)
        assert [p["nz_output"] for p in projs] == [False, False, True, False]
        assert events[6][1]["src"]._base is projs[2]["out"] and events[6][1]["dst"] is projs[3]["a"]

    serving(monkeypatch, 160, 0, exercise=exercise)


@pytest.mark.parametrize("clean", [False, True])
def test_wave1_32x5_warmup_and_greedy_stride(monkeypatch, clean):
    options = wave1(monkeypatch, PYASC_P8_VERIFY_CLEAN=str(int(clean)))

    def exercise(model, meta, verifier, events):
        cfg = State(additional_config=options, scheduler_config=State(max_num_batched_tokens=4608, max_num_seqs=32),
                    speculative_config=State(num_speculative_tokens=63))
        warmed = []
        runner = State(_model_forward=None, vllm_config=cfg, _dummy_run=lambda m, **kw: warmed.append(m))
        graphs = verifier.VerificationGraphs(runner)
        graphs.warmup()
        bucket = 160 if clean else 192
        assert next(b for b in graphs.buckets if b >= 32 * 5) == bucket
        assert (160 in warmed) == clean and 192 in warmed and 256 in warmed
        prefill = model.prefill_graphs
        contexts = sys.modules[PLUGIN + "prefill_graph"]
        mixed = []

        def record(*args):
            fixed = contexts.get_forward_context().attn_metadata["layer"]
            mixed.append((fixed.max_query_len, fixed.num_decodes))

        prefill.run = record
        ids = torch.zeros(1, dtype=torch.int32)
        prefill.warmup(None, ids, ids, 40960, 4608, 512, wide_drafts=True)
        assert ((1024, 160) in mixed) == clean and (1024, 256) in mixed and (4096, 192) in mixed
        logits = torch.empty(16, 151936, device="meta", dtype=torch.bfloat16)
        selected = verifier.greedy(logits, compact=not verifier.VERIFY_CLEAN)
        assert selected.stride(0) == (16 if clean else 1)
        assert (selected._base is not None) == clean
        data = selected.new_empty(64)
        commit = sys.modules["kernels.verified_sampling"]
        commit.commit_greedy_active(selected, data, data)
        commit.commit_greedy_pairs(selected, data, data, data, data)
        assert [args["id_stride"] for _, args in events[-2:]] == [selected.stride(0)] * 2

    serving(monkeypatch, 160, 0, verify_stops=list(range(5, 161, 5)), exercise=exercise)


def test_wave1_native_draft_prefill_and_rocket(monkeypatch):
    for key, value in STAGE3.items():
        monkeypatch.setenv(key, value)

    def exercise(model, meta, verifier, events):
        monkeypatch.setitem(sys.modules, "kernels.gemm.pack_weight_dsl", State(pack_weight=None))
        monkeypatch.setitem(sys.modules, "safetensors", State(safe_open=None))
        draft = load(monkeypatch, PLUGIN + "causal_draft")
        small = object.__new__(draft.QwenCausalDraft)
        for preset, env, expected in [
            ("baseline", {}, (4, False, False)),
            ("wave1", {"PYASC_DRAFT_GQA_RATIO": "4"}, (4, False, False)),
            ("wave1", {"PYASC_DRAFT_ROCKET": "0"}, (2, False, False)),
            ("wave1", {"PYASC_DRAFT_SPLIT_ROWS": "0"}, (2, True, False)),
            ("wave1", {}, (2, True, True)),
        ]:
            launch_options(True, "--pyasc-preset", preset, env=env)
            monkeypatch.setattr(draft, "os", State(getenv=env.get))
            small._configure_draft(None, None, None)
            assert (small.gqa_ratio, small.rocket, small.split_rows) == expected

        # One synthetic layer, running the real draft forward and small-M wrappers.
        def weight(n, k):
            return torch.empty(n, k, device="meta", dtype=torch.bfloat16)

        small.embeddings, small.head = weight(151936, 1024), weight(151936, 1024)
        small.weights = [(None, weight(4096, 1024), None, None, weight(1024,
                                                                       2048), None, weight(6144,
                                                                                           1024), weight(1024, 3072))]
        small.keys = small.values = torch.empty(1, 16, 8, 8, 128, 16, device="meta", dtype=torch.bfloat16)
        small.table = torch.arange(16, dtype=torch.int32)[None]
        small.norm = small.rope = None
        draft.embedding = lambda w, x: weight(len(x), 1024)
        draft.fused_add_rmsnorm = lambda x, residual, w: (x, x)
        draft.tiled_projection = lambda x, w, panel: weight(len(x), len(w))
        draft.fused_swiglu = lambda x: weight(len(x), 3072)
        draft.greedy = lambda x, **kw: torch.arange(len(x))
        draft.torch = State(tensor=lambda x, dtype, **kw: torch.tensor(x, dtype=dtype), int32=torch.int32,
                            int64=torch.int64, cat=torch.cat)
        small._forward(torch.arange(1024), torch.arange(1024), project_logits=False, prefix=0)
        name, kernel = events[-1]
        assert name == "fused_infer_attention_kernel" and kernel["q_heads"] == 16 and kernel["nz_rows"] == 0
        events.clear()
        small.width, small.start, small.offsets = 8, 124, torch.arange(8)
        small.tokens = small.offsets[None]
        small._group_desc, small._group_meta = draft._draft_groups(8, small.split_rows)
        small._refine_groups = draft._draft_groups(5, small.split_rows)
        assert small._block()[0].shape == (1, 6)
        verify = [args for name, args in events if name == "flash_verify_kernel"]
        assert [(v["num_rows"], v["gqa_ratio"], v["draft_window"]) for v in verify] == [(8, 2, 8), (5, 2, 8)]
        assert [v["desc"][:, 2].tolist() for v in verify] == [[4, 4], [2, 3]]
        narrow = [a for name, a in events if name == "direct_kernel" and a["n"] == 1024]
        assert [(a["m"], a["k"]) for a in narrow] == [(m, k) for m in (8, 5) for k in (2048, 3072)]
        assert all((a["tile_m"], a["width"], a["step"], a["mma_k"]) == (32, 64, 256, 64) for a in narrow)

    serving(monkeypatch, 1024, 0, exercise=exercise)


@pytest.mark.parametrize("rows,strong", [(160, 4), (192, 5), (256, 7)])
def test_wave1_indexed_fast_replay_and_fallback(monkeypatch, rows, strong):
    """Replay a full then a padded bucket using the same P5 workspace and P2/P10 graph."""
    commits = load(monkeypatch, "tests.test_p10_sync_bubble_cpu").commits

    env = {}
    options, _ = launch_options(True, "--pyasc-preset", "wave1", env=env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    n = 32

    def exercise(model, meta, verifier, events):
        policy = load(monkeypatch, PLUGIN + "spec_policy")
        proposer = proposer_class(monkeypatch)

        def output(**kwargs):
            return State(**kwargs)

        monkeypatch.setitem(sys.modules, "vllm", State(envs=State()))
        monkeypatch.setitem(sys.modules, "vllm.v1",
                            State(outputs=State(DraftTokenIds=output, ModelRunnerOutput=output)))
        monkeypatch.setitem(sys.modules, "vllm.v1.spec_decode.metadata", State(SpecDecodeMetadata=State))
        states = State(DecodeOnly=0, SpecDecoding=1, PrefillNoCache=2, ChunkedPrefill=3)
        monkeypatch.setitem(sys.modules, "vllm_ascend.attention.attention_v1", State(AscendAttentionState=states))
        prep = load(monkeypatch, PLUGIN + "fast_inputs")
        runner, bt = load(monkeypatch, "tests.test_fast_inputs")._make_runner(max_reqs=n, max_tokens=512,
                                                                              max_blocks=320, max_model_len=4096)
        runner.vllm_config = State(additional_config=options, model_config=State(logits_processors=[]),
                                   scheduler_config=State(max_num_batched_tokens=4608),
                                   speculative_config=State(num_speculative_tokens=63))
        runner.max_model_len = 4096
        runner._model_forward = None
        runner.get_model = lambda: model
        model._pyasc_verified_selected = None
        weight = torch.empty(151936, 4096, dtype=torch.bfloat16, device="meta")
        model.lm_head = State(quant_method=object(), weight=weight)
        b = runner.input_batch
        b.num_reqs, b.vocab_size = n, 151936
        b.req_ids = list(map(str, range(n)))
        b.req_id_to_index = {req: i for i, req in enumerate(b.req_ids)}
        b.spec_decode_unsupported_reqs = set()
        b.sampling_metadata = State(all_greedy=True, no_penalties=True, max_num_logprobs=None)
        params = State(max_tokens=512, min_tokens=0, allowed_token_ids=None, structured_outputs=None, logit_bias=None,
                       bad_words=None, extra_args=None, thinking_token_budget=None, prompt_logprobs=None)
        runner.requests = {req: State(sampling_params=params, num_tokens=128, output_token_ids=[]) for req in b.req_ids}
        b.num_prompt_tokens[:] = 120
        b.num_computed_tokens_cpu[:] = 127
        b.num_tokens_no_spec = np.full(n, 128, dtype=np.int32)
        b.num_tokens = b.num_tokens_no_spec.copy()
        b.is_token_ids = np.zeros_like(b.token_ids_cpu, dtype=bool)
        # Long copies cross a page. Two short matches disappear on rejection.
        b.token_ids_cpu[:strong, :128] = np.arange(1, strong + 1)[:, None]
        b.token_ids_cpu[strong, 126:128] = b.token_ids_cpu[strong, :2]
        b.token_ids_cpu[strong + 1, 127] = b.token_ids_cpu[strong + 1, 0]
        bt.block_table.np[:] = np.arange(n * 320).reshape(n, 320)[:, ::-1]
        runner._prepare_inputs = prep.FastSyncInputPrep(runner)
        runner._model_forward = graphs = verifier.VerificationGraphs(runner)
        runner.drafter = proposer(runner.vllm_config, runner)
        assert runner.drafter.indexed and runner.drafter.policy == "bucket_pack"
        assert runner._prepare_inputs.fast_verify and graphs.head_max == 256 and enabled(options)
        runner.execute_model = runner.take_draft_token_ids = runner.sample_tokens = lambda *a: pytest.fail("fallback")

        def update_states(sched):
            for req, pos in zip(sched.scheduled_cached_reqs.req_ids, sched.scheduled_cached_reqs.num_computed_tokens):
                b.num_computed_tokens_cpu[b.req_id_to_index[req]] = pos

        runner._update_states = update_states
        install_fast_spec_step(runner)
        loop = runner._pyasc_fast_step
        packed = loop.packed
        drafts = runner.drafter.propose([[int(t)] for t in b.token_ids_cpu[:, 127]])
        replay, reference = commits()
        meta.num_prefills = 0
        meta.slot_mapping, meta.block_tables = bt.slot_mapping.gpu, bt.block_table.gpu
        copies = []
        original = torch.Tensor.copy_

        def audit(dst, src, non_blocking=False):
            assert non_blocking
            copies.append((dst.data_ptr(), src.data_ptr(), dst.numel() * dst.element_size()))
            return original(dst, src, non_blocking=non_blocking)

        for step in range(2):
            widths = np.array(list(map(len, drafts)), dtype=np.int32) + 1
            stops = widths.cumsum().tolist()
            actual = stops[-1]
            assert actual == (rows if step == 0 else n + 31 * strong)
            assert drafts == policy.packed_drafts(runner.drafter, n, range(n), b.num_tokens_no_spec, b.token_ids_cpu)
            for row, req in enumerate(b.req_ids):
                owner, index = runner.drafter.indices[req]
                assert owner is runner.requests[req] and index.length == b.num_tokens_no_spec[row]
            starts = b.num_tokens_no_spec - 1
            cached = State(req_ids=b.req_ids[::-1], num_computed_tokens=starts[::-1].tolist(), resumed_req_ids=set(),
                           new_block_ids=[None] * n)
            sched = State(total_num_scheduled_tokens=actual, scheduled_new_reqs=[], finished_req_ids=set(),
                          scheduled_cached_reqs=cached, num_scheduled_tokens=dict(zip(b.req_ids, widths)),
                          scheduled_spec_decode_tokens={r: d
                                                        for r, d in zip(b.req_ids, drafts)
                                                        if d})
            if step == 0:
                for i, d in enumerate(drafts):
                    b.token_ids_cpu[i, 128:128 + len(d)] = d
                _, metadata, _ = runner._prepare_inputs(sched, widths)
                metadata.max_spec_len = max(metadata.num_draft_tokens)
                meta.actual_seq_lengths_q = stops
                graphs.replay(actual, runner.input_ids.gpu, runner.positions)
                graph, buffers, _, selected, committed = graphs.graphs[rows, 320, True, False]
                header = buffers[4]
                assert header[1:4].tolist() == [actual, 32, n]
                assert model._pyasc_verified_selected._pyasc_commit[0] is metadata
                path = ["active_head_kernel", "_active_tiles", "_active_ids", "_commit_packed", "_commit_pairs"]
                assert len(events) == 2 * (4 + len(path))
                for start in (0, 4 + len(path)):
                    flash, x = assert_o_dispatch(rows, events[start:start + 4], "flash_verify_opt_kernel", 1)[0]
                    assert [name for name, _ in events[start + 4:start + 4 + len(path)]] == path
                head, tiles, ids, commit, pairs = [args for _, args in events[-len(path):]]
                assert flash["score_addr"] is buffers[-1].scores and flash["tile_pages"] == 8 and flash["splits"] == 10
                assert flash["output"]._base is x and commit["id_stride"] == pairs["id_stride"] == 1
                assert all(arg.data_ptr() == header.data_ptr()
                           for arg in (flash["meta_addr"], head["meta"], tiles["meta"], ids["meta"], commit["header"],
                                       pairs["header"]))
                assert commit["packed"] is graphs.spec and pairs["output"] is packed.pairs
                assert pairs["ends"] is packed.ends and pairs["tokens"].data_ptr() == packed.buffers[0].data_ptr()
                assert pairs["selected"] is commit["selected"] is selected
                graph.replay = lambda: replay(packed, selected.numpy(), packed=graphs.spec, committed=committed)
                loop.remember()

            expected, target = [], []
            for row, d in enumerate(drafts):
                hits = len(d) if row < strong else len(d) // 2
                correction = row + 1 if row < strong else 10000 + step * n + row
                expected.append(d[:hits] + [correction])
                target.extend(expected[-1] + [-1] * (len(d) - hits))
            selected[:actual] = torch.tensor(target, dtype=torch.int32)
            if step == 0:
                graph.replay()
                assert reference(target, metadata, n) == expected
                conventional = committed[:n * 32].view(n, 32)
                assert [row[row >= 0].tolist() for row in conventional] == expected
                committed.fill_(-999)
                replay(packed, selected.numpy(), packed=graphs.spec, committed=committed, id_stride=16)
                assert [row[row >= 0].tolist() for row in conventional] == expected
            committed.fill_(-999)
            copies.clear()
            with monkeypatch.context() as audit_patch:
                audit_patch.setattr(torch.Tensor, "copy_", audit)
                runner.execute_model(sched)
                result = runner.sample_tokens(None)
            assert loop.hits == step + 1 and result.sampled_token_ids == expected
            assert torch.all(committed == -999)  # Conventional commit is inert for compact replay.
            assert copies == [(packed.device.data_ptr(), packed.host.data_ptr(), 16544 + (0 if step else n * 320 * 4)),
                              (packed.result.data_ptr(), packed.pairs.data_ptr(), 256)]
            groups = verifier.pack_verify_groups(stops, rows)
            groups[2] = 64 + n
            assert header[:len(groups)].tolist() == groups and packed.ends.tolist() == stops
            assert flash["desc_addr"][:groups[0]].flatten().tolist() == groups[4:]
            positions = [pos for start, width in zip(starts, widths) for pos in range(start, start + width)]
            owners = np.repeat(np.arange(n), widths)
            slots = [int(bt.block_table.np[i, pos // 128]) * 128 + pos % 128 for i, pos in zip(owners, positions)]
            assert flash["pos_addr"][:actual].tolist() == positions
            assert flash["slots_addr"].tolist() == slots + [-1] * (rows - actual)
            for i, req in enumerate(b.req_ids):
                runner.requests[req].num_tokens = int(b.num_tokens_no_spec[i])
                assert b.token_ids_cpu[i, starts[i] + 1:b.num_tokens_no_spec[i]].tolist() == expected[i]
            drafts = runner.take_draft_token_ids().draft_token_ids

        # A regular replay restages its own metadata, including after a packed layout change.
        graphs.replay(rows, runner.input_ids.gpu, runner.positions)
        assert header[1:4].tolist() == [rows, 32, n] and flash["score_addr"] is buffers[-1].scores
        # All 32 strong matches can fill 512 rows. P9 keeps the proposals
        # and P10 yields to regular verification above the wave1 head limit.
        repeated = np.full_like(b.token_ids_cpu, 11)
        wide = runner.drafter.batch_propose(n, range(n), b.num_tokens_no_spec, repeated)
        assert n + sum(map(len, wide)) == 512
        sched.total_num_scheduled_tokens = 512
        sched.scheduled_spec_decode_tokens = dict(zip(b.req_ids, wide))
        sched.num_scheduled_tokens = {req: 1 + len(d) for req, d in zip(b.req_ids, wide)}
        cached.num_computed_tokens = (b.num_tokens_no_spec[::-1] - 1).tolist()
        assert loop.prepare(sched) is None

    serving(monkeypatch, rows, 0, attention=env["PYASC_PREFILL_ATTN"], gemm=env["PYASC_PREFILL_GEMM"],
            exercise=exercise)


@pytest.mark.parametrize("mode", ["baseline", "v2", "v2_splitk", "auto"])
def test_wave1_flash_verify_overrides(monkeypatch, mode):
    env = {"PYASC_FLASH_VERIFY": mode}
    options, _ = launch_options(True, "--pyasc-preset", "wave1", env=env)
    monkeypatch.setenv("PYASC_FLASH_VERIFY", env["PYASC_FLASH_VERIFY"])
    events = serving(monkeypatch, 64, 0, verify_stops=[8, 16, 24, 32, 40, 48, 56, 64],
                     verify_config=State(additional_config=options))
    if mode == "baseline":
        assert [name for name, _ in events] == ["flash_verify_kernel", "O"] * 2
    elif mode == "v2":
        assert [name for name, _ in events] == ["flash_verify_opt_kernel", "O"] * 2
        assert events[0][1]["chunk_pages"] == 0 and events[0][1]["tile_pages"] == 8
    else:
        assert [name for name, _ in events] == ["flash_verify_opt_kernel", "merge_verify_kernel", "O"] * 2
        launch = events[0][1]
        assert (launch["tile_pages"], launch["splits"], launch["tail_only"]) == (4, 5, mode == "auto")


def test_no_switch_uses_release_layout(monkeypatch):
    events = serving(monkeypatch, 1024, 0, attention=None, gemm=None)
    assert events[-3][0] == "fused_infer_attention_kernel" and events[-3][1]["nz_rows"] == 0
    assert [name for name, _ in events[-2:]] == ["rows_to_panels", "direct_prefill_kernel"]


@pytest.mark.parametrize("prefix", [0, 128])
def test_separate_kernel_switches(monkeypatch, prefix):
    events = serving(monkeypatch, 1024, prefix, attention="baseline")
    assert events[-2][0] == "fused_infer_attention_kernel" and events[-2][1]["nz_rows"] == 1024
    assert events[-1][0] == "O" and events[-1][1][1:] == ("nz", 128, 256, 64)
    events = serving(monkeypatch, 1024, prefix, gemm="baseline")
    assert [name for name, _ in events] == ["paired_kernel", "rows_to_panels", "direct_prefill_kernel"] * 2


def double_buffered(fn, name):
    """The manual event offset must be a binary slot, not a score-ring index."""
    sources = []
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and ast.unparse(node.target) == name:
            sources.append(ast.unparse(node.iter) == "asc.static_range(2)")
        if isinstance(node, ast.Assign) and any(ast.unparse(target) == name for target in node.targets):
            expr = node.value
            sources.append(
                isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod) and ast.unparse(expr.right) == "2")
    return bool(sources) and all(sources)


def test_manual_m_mte1_ids_and_aiv_pipe_ownership():
    ids = set()
    for path in (ROOT / "kernels").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        for fn in functions:
            for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                where = (path.name, fn.name, call.lineno)
                if ast.unparse(call.func) == "asc.TPipe":
                    if "AIV_ONLY" in ast.unparse(fn.decorator_list):
                        continue
                    # Some mixed kernels create the pipe in an AIV helper.
                    # Check every call site and exclude the guard's else arm.
                    sites = [(fn, call)] if "MIX_AIC" in ast.unparse(
                        fn.decorator_list) else [(caller, c)
                                                 for caller in functions
                                                 for c in ast.walk(caller)
                                                 if isinstance(c, ast.Call) and ast.unparse(c.func) == fn.name]
                    assert sites, where
                    for caller, site in sites:
                        if "AIV_ONLY" in ast.unparse(caller.decorator_list):
                            continue
                        assert any(site in ast.walk(stmt) for branch in ast.walk(caller)
                                   if isinstance(branch, ast.If) and ast.unparse(branch.test) == "asc.ascend_is_aiv()"
                                   for stmt in branch.body), where
                if not call.args or ast.unparse(call.args[0]) != "asc.HardEvent.M_MTE1":
                    continue
                assert ast.unparse(call.func) in ("asc.set_flag", "asc.wait_flag"), where
                event = call.args[1]
                if isinstance(event, ast.Constant):
                    ids.add(event.value)
                    assert event.value in (3, 4, 5), where
                    continue
                assert ast.unparse(event) in ("3 + slot", "3 + bank", "3 + half", "4 - half"), where
                index = event.right.id
                if not double_buffered(fn, index):
                    # qk_columns/pv_depth receive slot from the v1 and paired v2 steps.
                    assert path.stem == "raw_prefill_tiles_opt" and fn.name in ("qk_columns", "pv_depth"), where
                    arg = [p.arg for p in fn.args.args].index(index)
                    for source in (path, path.with_name("raw_prefill_pair.py")):
                        callers = ast.parse(source.read_text(encoding="utf8"))
                        sites = [(f, c) for f in callers.body if isinstance(f, ast.FunctionDef) for c in ast.walk(f)
                                 if isinstance(c, ast.Call) and ast.unparse(c.func) == fn.name]
                        assert sites and all(double_buffered(f, ast.unparse(c.args[arg])) for f, c in sites), where
                ids.update((3, 4))
    assert ids == {3, 4, 5}
