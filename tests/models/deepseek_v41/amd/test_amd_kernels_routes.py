# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's amd_kernels routes.

Host: route selection and the per-call decisions that must agree across ranks
or across the target and draft models. GPU (one gfx950): each route against
the stock vLLM path it replaces, on both sides of its row range, eager and
under graph replay. These check the glue (argument order, layouts, fallbacks);
the kernels' own numerics are amd-kernels' tests. The stock references are the
served ROCm path, so the GPU tests need `VLLM_ROCM_USE_AITER=1` in the
environment (read at import time)."""

import sys
import types

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.deepseek_v41.amd import (
    akr_experts,
    akr_indexer,
    akr_mhc,
    akr_mla,
    akr_moe,
    akr_routes,
    akr_sample,
)
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
from vllm.platforms import current_platform

# the GPU module fixture owns the distributed state for all its tests
pytestmark = pytest.mark.skip_global_cleanup

H = 5120
HC = 4


@pytest.fixture
def routes(monkeypatch):
    """Resolve the process's routes from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def set_routes(disabled=()):
        ROUTES.reset()
        cfg = VllmConfig(
            kernel_config=KernelConfig(
                amd_kernels=AmdKernelsConfig(disabled_routes=list(disabled))
            )
        )
        with set_current_vllm_config(cfg):
            ROUTES.routes()

    set_routes()
    yield set_routes
    ROUTES.reset()


def test_off_routes_need_no_amd_kernels(monkeypatch):
    """Without the package every route is off, and the per-step entry points
    the model always calls return before importing it."""
    monkeypatch.setitem(sys.modules, "amd_kernels", None)
    amd_kernels_routes.available.cache_clear()
    ROUTES.reset()
    with set_current_vllm_config(VllmConfig()):
        assert ROUTES.routes() == frozenset()
    logits = torch.zeros(1, 6, 8)
    assert (
        akr_sample.markov_chain(None, None, logits, None, None, None, None, logits)
        is None
    )
    ROUTES.reset()
    amd_kernels_routes.available.cache_clear()


def test_fused_ep8_branch_follows_the_dp_max(monkeypatch):
    """Every rank must take the same branch: a rank with 3 rows falls back to
    MegaMoE when another rank of its DP group has more than 1024."""
    dp_max = {"rows": 700}
    monkeypatch.setattr(akr_experts, "dp_max_tokens", lambda m: max(m, dp_max["rows"]))
    experts = types.SimpleNamespace(akr=object())
    assert akr_experts.serves(experts, 3)
    dp_max["rows"] = akr_routes.MAX_ROWS + 1
    assert not akr_experts.serves(experts, 3)
    assert not akr_experts.serves(types.SimpleNamespace(akr=None), 3)


def test_draft_post_load_keeps_the_target_routes(routes):
    """The DSpark draft (128 experts) has no 384-expert layer; its post_load
    must not take the target's routes out (the failure is process-wide)."""
    model = types.SimpleNamespace(modules=lambda: [])
    akr_moe.post_load(model, draft=True)
    akr_experts.post_load(model, draft=True)
    assert ROUTES.failed() == {}
    akr_moe.post_load(model, draft=False)
    assert {"router", "shared_expert"} <= set(ROUTES.failed())
    assert not ROUTES.on("mhc_ffn")


def test_aux_hidden_state_deferral(routes, monkeypatch):
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m, with_aux=False: True)
    layers = [
        types.SimpleNamespace(
            akr_mhc=types.SimpleNamespace(ready=True), engram=None, mono=None
        )
        for _ in range(40)
    ]
    layers[1].engram = object()
    model = types.SimpleNamespace(
        layers=layers,
        end_layer=40,
        use_sequence_parallel=False,
        decoder_replay_layers=None,
        decoder_replay_start=40,
        akr_tail_ready=True,
    )
    layer_ids = range(40)
    assert akr_mhc.defer_aux(model, 37, layer_ids, 192)
    # Engram injects between the post-mix and the seam
    assert not akr_mhc.defer_aux(model, 1, layer_ids, 192)
    # the model tail emits the last one, on decode rows only
    assert akr_mhc.defer_aux(model, 40, layer_ids, 192)
    assert not akr_mhc.defer_aux(model, 40, layer_ids, 2048)
    routes(disabled=("mhc_seam",))
    assert not akr_mhc.defer_aux(model, 37, layer_ids, 192)


def test_indexer_route_skip_decode_ends_with_its_call(monkeypatch):
    cls = DeepseekV41ROCMAiterMLAAttention
    op = types.SimpleNamespace(skip_decode=False)
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.akr = object()
    layer.indexer = types.SimpleNamespace(indexer_op=op)
    seen = []

    def dispatch(*args):
        op.skip_decode = True
        return True

    monkeypatch.setattr(akr_indexer, "dispatch", dispatch)
    monkeypatch.setattr(
        cls.__mro__[1],
        "_sparse_indexer_and_attn",
        lambda *args: seen.append(op.skip_decode),
    )
    cls._sparse_indexer_and_attn(layer, None, 0, *[None] * 6)
    assert seen == [True] and not op.skip_decode


def test_fused_ep8_shared_prerequisite(routes):
    assert "fused_ep8_shared" in ROUTES.names
    assert "fused_ep8_shared" not in ROUTES.resolve(True, ("fused_ep8",), True)
    on = ROUTES.resolve(True, ("fused_ep8_shared",), True)
    assert "fused_ep8" in on and "fused_ep8_shared" not in on
    assert ROUTES.on("fused_ep8_shared")
    routes(disabled=("fused_ep8_shared",))
    assert ROUTES.on("fused_ep8") and not ROUTES.on("fused_ep8_shared")
    routes()
    ROUTES.fail("fused_ep8", "test")
    assert not ROUTES.on("fused_ep8_shared")


class _Ep:
    """A fused EP context that shares up to `bound` rows of the DP maximum."""

    def __init__(self, bound):
        self.bound = bound
        self.calls = []

    def shares(self, w, m, rows_hint=None):
        return w is not None and max(m, rows_hint or 0) <= self.bound

    def __call__(self, x, x_scale, w, topk_weights, topk_ids, rows_hint=None):
        self.calls.append(w)
        return x


def _fused_experts(bound=512, shared="shared"):
    ep = _Ep(bound)
    return types.SimpleNamespace(akr=akr_experts.FusedEp8(ep, "routed", shared)), ep


def test_fused_ep8_shared_gate_follows_the_dp_max(monkeypatch):
    """The shared expert joins the launch on MXFP8 rows up to the kernel's
    bound on the DP maximum; every other served call runs the routed experts
    alone (the MoE block then runs the stock shared expert)."""
    dp_max = {"rows": 0}
    monkeypatch.setattr(akr_experts, "dp_max_tokens", lambda m: max(m, dp_max["rows"]))
    experts, ep = _fused_experts()
    qx = types.SimpleNamespace(data=torch.zeros(3, 8), scale=torch.zeros(3, 1))
    x = torch.zeros(3, 8)
    assert akr_experts.shares(experts, 3, qx)
    assert not akr_experts.shares(experts, 3, None)
    akr_experts.forward(experts, x, None, None, qx)
    akr_experts.forward(experts, x, None, None, None)
    dp_max["rows"] = 513
    assert not akr_experts.shares(experts, 3, qx)
    akr_experts.forward(experts, x, None, None, qx)
    assert ep.calls == ["shared", "routed", "routed"]
    dp_max["rows"] = akr_routes.MAX_ROWS + 1
    assert not akr_experts.shares(experts, 3, qx)
    assert akr_experts.forward(experts, x, None, None, qx) is None
    dp_max["rows"] = 0
    assert not akr_experts.shares(_fused_experts(shared=None)[0], 3, qx)
    assert not akr_experts.shares(types.SimpleNamespace(akr=None), 3, qx)


def test_fused_shared_skips_the_shared_expert_chain(monkeypatch):
    """Where the launch shares, the MoE block runs no shared expert: the
    `mhc_ffn` epilogue declines and the block returns the launch's output."""
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MoE

    share = {"on": True}
    monkeypatch.setattr(akr_experts, "shares", lambda e, m, q: share["on"])

    def no_shared(*args):
        raise AssertionError("the shared expert ran")

    shared = types.SimpleNamespace(akr=types.SimpleNamespace(activation=no_shared))
    moe = types.SimpleNamespace(use_mega_moe=True, shared_experts=shared, experts=None)
    x = torch.zeros(4, 8)
    assert akr_moe.forward_parts(moe, x, None, object()) is None

    block = DeepseekV4MoE.__new__(DeepseekV4MoE)
    torch.nn.Module.__init__(block)
    block.experts = None
    block.shared_experts = no_shared
    block._forward_mega_moe_routed = lambda h, ids, q: "routed + shared"
    assert block._forward_mega_moe(x, None, object()) == "routed + shared"
    share["on"] = False
    block.shared_experts = None
    block._forward_mega_moe_routed = lambda h, ids, q: "routed"
    assert block._forward_mega_moe(x, None, object()) == "routed"


def _shuffle16(w: torch.Tensor) -> torch.Tensor:
    """AITER's (16, 16) shuffle of a 1-byte [N, K] weight."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous()


def _shared_moe(monkeypatch, *, in_place: bool, limit=10.0, inter=64, hidden=128):
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    gen = torch.Generator().manual_seed(0)
    stock = {}
    for name, (n, k) in (
        ("gate_up_proj", (2 * inter, hidden)),
        ("down_proj", (hidden, inter)),
    ):
        w = torch.randint(0, 120, (n, k), dtype=torch.uint8, generator=gen)
        scale = torch.randint(118, 124, (n // 32, k // 32), dtype=torch.uint8)
        shuffled = _shuffle16(w).view(n, k)
        fp8 = torch.float8_e4m3fn
        stock[name] = (
            (shuffled.view(fp8), scale, shuffled.view(fp8))
            if in_place
            else (w.view(fp8), scale, shuffled.view(fp8))
        )
        stock[name + ".row_major"] = w
    act = SiluAndMulWithClamp.__new__(SiluAndMulWithClamp)
    act.swiglu_limit = limit
    mlp = types.SimpleNamespace(
        act_fn=act,
        _gateup_scale=None,
        gate_up_proj="gate_up_proj",
        down_proj="down_proj",
    )
    monkeypatch.setattr(akr_experts, "stock_mxfp8", lambda linear: stock[linear])
    experts = types.SimpleNamespace(hidden_size=hidden, intermediate_size=inter)
    return types.SimpleNamespace(shared_experts=mlp, experts=experts), stock


@pytest.mark.parametrize("in_place", [True, False])
def test_fused_shared_takes_the_fp8_shared_expert_row_major(monkeypatch, in_place):
    """The kernel takes the checkpoint's FP8 bytes row-major: a weight AITER
    shuffled in place is unshuffled, a kept row-major weight is used as is."""
    moe, stock = _shared_moe(monkeypatch, in_place=in_place)
    assert akr_experts._shared_fp8(moe, check=True) is None
    out = akr_experts._shared_fp8(moe)
    assert isinstance(out, tuple)
    w13, s13, w2, s2 = out
    assert torch.equal(w13.view(torch.uint8), stock["gate_up_proj.row_major"])
    assert torch.equal(w2.view(torch.uint8), stock["down_proj.row_major"])
    assert s13.shape == (128 // 32, 128 // 32) and s2.shape == (128 // 32, 64 // 32)


def test_fused_shared_declines_other_shared_experts(monkeypatch):
    moe, _ = _shared_moe(monkeypatch, in_place=True, limit=7.0)
    assert "clamped" in str(akr_experts._shared_fp8(moe, check=True))
    moe, _ = _shared_moe(monkeypatch, in_place=True)
    moe.experts.intermediate_size = 32
    assert "want" in str(akr_experts._shared_fp8(moe, check=True))
    moe, _ = _shared_moe(monkeypatch, in_place=True)
    moe.shared_experts = None
    assert akr_experts._shared_fp8(moe, check=True) == "no shared expert"


def test_fused_shared_declines_bf16_moe_input(monkeypatch):
    """A pool with the shared expert takes MXFP8 rows only: the route needs the
    MoE input as codes on every call, also where the mHC overlap seam may run."""
    from vllm.models.deepseek_v41.amd import akr_mhc

    def layer(seam, overlap=None, mhc=None):
        return types.SimpleNamespace(
            ffn_seam_mxfp8=seam, mhc_overlap=overlap, akr_mhc=mhc
        )

    assert "not MXFP8" in str(akr_experts._codes_in(layer(False)))
    assert akr_experts._codes_in(layer(True)) is None
    assert "overlap" in str(akr_experts._codes_in(layer(True, object())))
    monkeypatch.setattr(akr_experts.ROUTES, "on", lambda route: True)
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m: m <= 64)
    assert "overlap" in str(akr_experts._codes_in(layer(True, object(), object())))
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m: True)
    assert akr_experts._codes_in(layer(True, object(), object())) is None


def test_fused_shared_rebinds_the_mega_moe_runtimes(monkeypatch):
    """After the swap, the MegaMoE parameters and the runtimes bound to them
    hold views of the new weights, not the replaced tensors."""
    old = [torch.zeros(8, dtype=torch.uint8) for _ in range(4)]
    new = [torch.ones(8, dtype=torch.uint8) for _ in range(4)]
    names = ("w13", "w13_scale", "w2", "w2_scale")
    routed = types.SimpleNamespace(**dict(zip(names, new)))
    monkeypatch.setattr(akr_experts, "_shared_fp8", lambda moe: ("shared",))
    monkeypatch.setattr(
        akr_experts,
        "_weights",
        lambda experts, shared: types.SimpleNamespace(routed=lambda: routed),
    )
    runtime = types.SimpleNamespace(
        _s1_w1=old[0], _s1_w1_scale=old[1], w2=old[2], w2_scale=old[3]
    )
    params = [torch.nn.Parameter(t, requires_grad=False) for t in old]
    experts = types.SimpleNamespace(
        w13_weight=params[0],
        w13_weight_scale=params[1],
        w2_weight=params[2],
        w2_weight_scale=params[3],
        _runtimes=[(1024, runtime)],
    )
    akr_experts._with_shared(experts, None)
    bound = (runtime._s1_w1, runtime._s1_w1_scale, runtime.w2, runtime.w2_scale)
    for param, rt, t in zip(params, bound, new):
        assert param.data.data_ptr() == t.data_ptr()
        assert rt.data_ptr() == t.data_ptr()


# ---------------------------------------------------------------- GPU


def _gpu_ready() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950() or not rocm_aiter_ops.is_enabled():
        return False
    try:
        import amd_kernels.gemm as gemm
    except ImportError:
        return False
    return hasattr(gemm, "prepare_mxfp8_linear")


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


@pytest.fixture(scope="module")
def vllm_config():
    # without AITER the stock MXFP8 linears keep no preshuffled weight and the
    # stock routers and shared-expert activation take paths DSv4.1 on ROCm
    # does not serve
    if not _gpu_ready():
        pytest.skip("needs gfx950, the amd_kernels op entries and AITER")
    from vllm.config import ModelConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.network_utils import get_open_port

    model_config = ModelConfig(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        language_model_only=True,
        max_model_len=4096,
    )
    cfg = VllmConfig(model_config=model_config)
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
        )
        initialize_model_parallel(1, 1)
        ROUTES.reset()
        assert ROUTES.routes() == frozenset(ROUTES.names)
        yield cfg
        ROUTES.reset()
        cleanup_dist_env_and_memory()


def _check_replay(fn, refill):
    """fn() captured once in a CUDA graph, replayed after refill() writes new
    inputs in place: the same result as an eager call on them."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    refill()
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out, fn(), rtol=0, atol=0)


def _load_random(module: torch.nn.Module, seed: int) -> None:
    """Random MXFP8 codes and E8M0 scales, then the stock post-processing."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in module.parameters():
        if p.dtype == torch.float8_e4m3fn:
            values = torch.randn(p.shape, device="cuda", generator=gen) * 0.5
            p.data.copy_(values.to(p.dtype))
        elif p.element_size() == 1:
            # E8M0 scales of 32 x 32 blocks (2^-9 .. 2^-4), expanded per row
            # as the checkpoint loader does
            shape = (-(-p.shape[0] // 32), *p.shape[1:])
            blocks = torch.randint(118, 124, shape, device="cuda", generator=gen)
            rows = blocks.repeat_interleave(32, dim=0)[: p.shape[0]]
            p.data.copy_(rows.to(torch.uint8).view(p.dtype))
        else:
            p.data.copy_(torch.randn(p.shape, device="cuda", generator=gen) * 0.02)
    for sub in module.modules():
        method = getattr(sub, "quant_method", None)
        if method is not None:
            method.process_weights_after_loading(sub)


def _mxfp8_linear(vllm_config, n, k, prefix, seed, bmm_batch_size=None):
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16):
        linear = ReplicatedLinear(
            k, n, bias=False, quant_config=vllm_config.quant_config, prefix=prefix
        ).cuda()
    if bmm_batch_size is not None:
        linear.bmm_batch_size = bmm_batch_size
    _load_random(linear, seed)
    return linear


def _codes(x: torch.Tensor):
    """`norm_dual`'s output form: MXFP8 rows whose scales are the first rows of a
    buffer padded to 32 rows."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    codes, scale = mxfp8_e4m3_quantize(x)
    m = x.shape[0]
    padded = torch.empty(
        (m + 31) // 32 * 32, scale.shape[1], dtype=torch.uint8, device=x.device
    )
    padded[:m] = scale.view(torch.uint8)
    return akr_routes.quant_activation(codes, padded[:m], x.dtype)


@pytest.mark.parametrize(
    "prefix, n, k, codes, m",
    [
        ("model.layers.0.attn.wq_a", 1792, 5120, False, 128),
        ("model.layers.2.attn.indexer.wq_b", 4096, 1280, True, 32),
        # the entry from 769 rows, AITER's GEMM on the same codes below
        ("model.layers.0.attn.wq_b", 32768, 1280, True, 768),
        ("model.layers.0.attn.wq_b", 32768, 1280, True, 769),
    ],
)
def test_dense_mxfp8_matches_stock(vllm_config, prefix, n, k, codes, m):
    """`dense_gemm` on bf16 rows or on `norm_dual`'s MXFP8 codes."""
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

    linear = _mxfp8_linear(vllm_config, n, k, prefix, 1)
    gemm = akr_routes.mxfp8_linear(linear)
    assert not isinstance(gemm, str | None)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if codes:
        assert takes_rocm_mxfp8_input(linear)
        x = _codes(x)
    out = akr_routes.linear_call(gemm, x)
    assert (out is not None) == (m != 768)
    if out is not None:
        ref, _ = linear(x)
        assert cos(out, ref) > 0.99999


def _attn(vllm_config, seed):
    """An attention layer's state with the wo_a / wo_b routes bound as at load."""
    from amd_kernels.gemm import prepare_mxfp8_grouped_gemm

    wo_a = _mxfp8_linear(
        vllm_config,
        8 * 1024,
        4096,
        "model.layers.0.attn.wo_a",
        seed,
        bmm_batch_size=8,
    )
    wo_b = _mxfp8_linear(vllm_config, 5120, 8192, "model.layers.0.attn.wo_b", seed + 1)
    w = getattr(wo_a, "weight_preshuffled", None)
    if w is None:
        pytest.skip("the stock wo_a kept no AITER-preshuffled weight")
    akr = types.SimpleNamespace(
        wo_a=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8),
        wo_a_bf16=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8, mxfp8_out=False),
        wo_b=akr_routes.mxfp8_linear(wo_b),
        want_codes=False,
    )
    assert not isinstance(akr.wo_a, str) and not isinstance(akr.wo_b, str | None)
    layer = types.SimpleNamespace(akr=akr, gemm_rs=None, n_local_groups=8)
    return layer, wo_a, wo_b


@pytest.mark.parametrize("m", [768, 769])
def test_wo_a_wo_b_chain_matches_stock(vllm_config, m):
    """The `wo_b` route through `akr_mla.wo_a_wo_b` (wo_a's bf16 output, then
    the dense entry) against the stock chain; None, having launched nothing,
    below 769 rows."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, wo_b = _attn(vllm_config, 7)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    out = akr_mla.wo_a_wo_b(layer, qx)
    assert (out is not None) == (m >= 769)
    if out is None:
        return
    assert out.shape == (m, 5120) and out.dtype == torch.bfloat16
    z = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    ref, _ = wo_b(z.flatten(1).contiguous())
    assert cos(out, ref) > 0.999

    def refill():
        new = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
        qx.data.copy_(new.data)
        qx.scale.copy_(new.scale)

    _check_replay(lambda: akr_mla.wo_a_wo_b(layer, qx), refill)


@pytest.mark.parametrize("m", [16, 1024])
def test_grouped_wo_a_matches_stock(vllm_config, m):
    """wo_a with the MXFP8 epilogue vs the stock grouped GEMM (bf16 out)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, _ = _attn(vllm_config, 4)
    assert akr_mla.wo_a_rows_ok(layer, m)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    z = akr_mla.wo_a(layer, qx)
    assert z is not None
    ref = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    out = dequant_mxfp8_to_bf16(z.data, z.scale)
    assert cos(out, ref.flatten(1)) > 0.999


def test_lm_head_matches_logits_processor(vllm_config):
    from amd_kernels.gemm import prepare_bf16_gemm

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.deepseek_v41.amd import akr_draft

    weight = torch.randn(129280, H, device="cuda", dtype=torch.bfloat16) * 0.02
    head = types.SimpleNamespace(
        weight=weight,
        tp_size=1,
        akr_lm_head=prepare_bf16_gemm(weight, shuffle=False),
    )
    processor = LogitsProcessor(129280)
    x = torch.randn(128, H, device="cuda", dtype=torch.bfloat16)
    out = akr_draft.lm_head_logits(processor, head, x)
    assert out is not None and cos(out, x @ weight.T) > 0.9999
    # vLLM's dispatch wins at 64 rows
    assert akr_draft.lm_head_logits(processor, head, x[:64]) is None


@pytest.fixture(scope="module")
def moe(vllm_config):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    gate = GateLinear(
        input_size=H,
        output_size=384,
        bias=False,
        out_dtype=torch.float32,
        params_dtype=torch.bfloat16,
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(5)
    gate.weight.data.copy_(torch.randn(384, H, device="cuda", generator=gen) * 0.05)
    gate.e_score_correction_bias = torch.randn(384, device="cuda", generator=gen) * 0.1
    gate.tid2eid = None
    gate.bias_vl = None
    module = types.SimpleNamespace(
        gate=gate,
        n_activated_experts=6,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.5,
        image_sentinel_lo=0,
    )
    module.akr_router = akr_moe._router(module)
    assert module.akr_router is not None and not isinstance(module.akr_router, str)
    return module


def _stock_router(moe, x):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )

    logits, _ = moe.gate(x)
    return fused_topk_bias(
        hidden_states=x,
        gating_output=logits,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=moe.gate.e_score_correction_bias,
        topk=6,
        renormalize=True,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.5,
        bias_vl=None,
        image_sentinel_lo=0,
    )


@pytest.mark.parametrize("m", [1, 1024, 1025])
def test_router_matches_stock(moe, m):
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
    out = akr_moe.router_topk(moe, x)
    if m > 1024:
        assert out is None
        return
    assert out is not None
    weights, ids = out
    ref_weights, ref_ids = _stock_router(moe, x)
    # the 6th and 7th scores may tie within the GEMMs' fp32 rounding
    same = (ids.sort(dim=1).values == ref_ids.sort(dim=1).values).all(dim=1)
    assert same.float().mean() >= 0.99
    exact = (ids == ref_ids).all(dim=1)
    torch.testing.assert_close(weights[exact], ref_weights[exact], rtol=1e-4, atol=1e-5)
    _check_replay(lambda: akr_moe.router_topk(moe, x), x.normal_)


@pytest.fixture(scope="module")
def mlp(vllm_config):
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    hf = vllm_config.model_config.hf_config
    with set_default_torch_dtype(torch.bfloat16):
        module = DeepseekV4MLP(
            hidden_size=hf.hidden_size,
            intermediate_size=hf.moe_intermediate_size * hf.n_shared_experts,
            hidden_act=hf.hidden_act,
            swiglu_limit=hf.swiglu_limit,
            quant_config=vllm_config.quant_config,
            reduce_results=False,
            prefix="model.layers.5.ffn.shared_experts",
        ).cuda()
    _load_random(module, seed=3)
    gate_up = akr_moe._shared_gate_up(module)
    if gate_up is None or isinstance(gate_up, str):
        pytest.skip("the stock linears did not keep a preshuffled MXFP8 weight")
    module.akr = akr_moe.SharedExpert(module, gate_up)
    module.akr.warmup(module)
    return module


# up to 16 rows the "swiglu" plan, up to 192 the "stock" one, then off
@pytest.mark.parametrize("m", [16, 192, 193])
def test_shared_expert_matches_stock(mlp, m):
    """The mhc_ffn epilogue's input (gate_up + clamped SiLU-mul as MXFP8, here
    through the stock down) vs the stock chain."""
    gen = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    ref = mlp(x)
    for x_quant in (None, _codes(x)):
        out = mlp.akr.chain(mlp, x, x_quant)
        if m > 192:
            assert out is None
            continue
        assert out is not None and out.shape == ref.shape and out.dtype == ref.dtype
        assert cos(out, ref) > 0.9999
    if m <= 192:
        _check_replay(lambda: mlp.akr.chain(mlp, x, None), x.normal_)


@pytest.fixture(scope="module")
def seam(vllm_config):
    from vllm.model_executor.layers.mhc import MHCPreDelayedOp

    gen = torch.Generator(device="cuda").manual_seed(0)
    fn = torch.randn(24, HC * H, device="cuda", generator=gen) * 0.02
    layer = types.SimpleNamespace(
        hc_attn_fn=fn,
        hc_ffn_fn=fn.flip(0).contiguous(),
        attn_norm=types.SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(H, device="cuda", generator=gen)).bfloat16()
        ),
    )
    mhc = akr_mhc.AkrMhc(layer, vllm_config)
    mhc.post_load()
    assert mhc.ready
    return types.SimpleNamespace(mhc=mhc, layer=layer, stock=MHCPreDelayedOp())


def _seam_call(seam, m, *, ours, aux=False, quant=False):
    gen = torch.Generator(device="cuda").manual_seed(m)
    residual = (torch.randn(m, HC, H, device="cuda", generator=gen) * 2).bfloat16()
    sublayer_out = torch.randn(m, H, device="cuda", generator=gen).bfloat16()
    post = torch.sigmoid(torch.randn(m, HC, 1, device="cuda", generator=gen)) * 2
    comb = torch.softmax(torch.randn(m, HC, HC, device="cuda", generator=gen), -1)
    pre = torch.sigmoid(torch.randn(m, HC, device="cuda", generator=gen)) + 1e-6
    args = (
        residual,
        seam.layer.hc_ffn_fn,
        torch.tensor([0.5, 0.7, 0.9], device="cuda"),
        torch.linspace(-0.5, 0.5, 24, device="cuda"),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
    )
    kwargs = dict(
        pre_mix=pre,
        norm_weight=seam.layer.attn_norm.weight,
        norm_eps=1e-6,
        sublayer_out=sublayer_out,
        post_layer_mix=post,
        comb_res_mix=comb,
    )
    if not ours:
        return seam.stock(*args, **kwargs)
    seam.mhc.want_aux, seam.mhc.want_quant = aux, quant
    return seam.mhc.pre(seam.stock, *args, **kwargs)


@pytest.mark.parametrize("m", [16, 384, 385])
def test_mhc_seam_matches_stock(seam, m):
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True)
    for got, want in zip(out, ref):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert cos(got, want) > 0.9999


@pytest.mark.parametrize("m", [16, 768])
def test_mhc_seam_extra_outputs(seam, m):
    """The stream mean (DSpark aux hidden state) at any row count, and the
    MXFP8 copy of the layer input for the MoE."""
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True, aux=True, quant=m <= 384)
    assert cos(seam.mhc.last_aux, ref[0].float().mean(dim=1)) > 0.9999
    assert cos(out[3], ref[3]) > 0.9999
    if m <= 384:
        codes = seam.mhc.quant_output(torch.bfloat16)
        assert codes is not None and codes.data.shape == (m, H)
