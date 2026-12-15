# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `fused_ep8`: DeepSeek-V4.1-Flash's routed experts under EP8 as one
persistent amd_kernels launch per rank (MXFP8 quant, dispatch, GEMM1 with
clamped SwiGLU, GEMM2, combine), behind `DeepseekV4AiterMegaMoEExperts`
(`moe.prepare_expert_parallel`).

The kernel reads the tensors MegaMoE already holds (no copy, so EPLB's in-place
weight migration covers it too), and MegaMoE stays the fallback of every call.
Dispatch and combine are collective: the branch is decided on the DP-group
maximum row count of the step, so all EP ranks take the same one; above
`MAX_ROWS` rows per rank MegaMoE runs. Building the expert-parallel context and
its warm-up are collectives too; both run at load on every rank in the same
order, before graph capture.

Route `fused_ep8_shared` (target layers): the layer's FP8 shared expert, as the
checkpoint holds it (E4M3 with 32 x 32 E8M0 block scales), runs in the same
launch, so the call returns routed + shared and the MoE block skips its own
shared expert. The kernel takes it on MXFP8 rows up to its bound
(`ExpertParallel.shares`, on the DP-group maximum as above); other calls run
the routed experts alone and the MoE block runs the stock shared expert. Its
context takes no bf16 rows, so the route fails at load unless every target
layer's MoE input is MXFP8 codes on every call. The kernel's weights hold the
routed experts followed by the shared one, and the MegaMoE tensors become views
of them, so the routed bytes stay single.
"""

import inspect
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import dp_max_tokens
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.amd.akr_routes import (
    MAX_ROWS,
    ROUTES,
    decode_rows,
    stock_mxfp8,
)

logger = init_logger(__name__)

SHARED = "fused_ep8_shared"
# the clamped SwiGLU the kernel applies to the shared expert
SHARED_SWIGLU_LIMIT = 10.0


class FusedEp8:
    """`DeepseekV4AiterMegaMoEExperts.akr` of one layer: the routed experts and,
    with `fused_ep8_shared`, the same experts followed by the shared one."""

    def __init__(self, ep, weights, shared=None) -> None:
        self.ep = ep
        self.weights = weights
        self.shared = shared


def serves(experts, m: int) -> bool:
    return (
        getattr(experts, "akr", None) is not None
        and decode_rows(m)
        and dp_max_tokens(m) <= MAX_ROWS
    )


def shares(experts, m: int, x_quant: QuantizedActivation | None) -> bool:
    """Whether the fused call of `experts` on `m` rows also runs the shared
    expert, so the MoE block must not."""
    st = getattr(experts, "akr", None)
    return (
        st is not None
        and st.shared is not None
        and x_quant is not None
        and serves(experts, m)
        and st.ep.shares(st.shared, m, dp_max_tokens(m))
    )


def forward(
    experts,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_quant: QuantizedActivation | None,
) -> torch.Tensor | None:
    m = hidden_states.shape[0]
    if not serves(experts, m):
        return None
    st = experts.akr
    x, x_scale = (
        (hidden_states, None) if x_quant is None else (x_quant.data, x_quant.scale)
    )
    weights = st.shared if shares(experts, m, x_quant) else st.weights
    return st.ep(
        x, x_scale, weights, topk_weights, topk_ids, rows_hint=dp_max_tokens(m)
    )


# expert-parallel contexts of this process, by layer geometry and shared slot
_contexts: dict[tuple[int, ...], Any] = {}


def post_load(model, draft: bool) -> None:
    """Attach the kernel to every eligible layer and build the expert-parallel
    context (collectives: same order on every rank, before graph capture)."""
    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts

    layers = []
    for experts in model.modules():
        if not isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            continue
        if not experts._runtimes:
            why = "not finalized"
        elif experts.fuse_shared_expert:
            why = "the shared expert is fused into the routed experts"
        elif experts.swiglu_limit not in (0.0, 10.0):
            why = f"SwiGLU limit {experts.swiglu_limit}"
        else:
            why = None
            layers.append(experts)
        if why is not None:
            logger.info_once(
                "amd_kernels fused_ep8 off for %s: %s", experts.prefix, why
            )
    if not layers:
        if not draft:
            ROUTES.fail("fused_ep8", "no eligible MegaMoE layer")
        return
    # only the target: the draft must not take the route out (process-wide)
    owners = None
    if not draft and ROUTES.on(SHARED):
        owners = _shared_owners(model, layers)
        if isinstance(owners, str):
            ROUTES.fail(SHARED, owners)
            owners = None
    first = layers[0]
    ctx = _context(first, owners is not None)
    if isinstance(ctx, str) and owners is not None:
        ROUTES.fail(SHARED, ctx)
        owners = None
        ctx = _context(first, False)
    if isinstance(ctx, str):
        logger.info("amd_kernels fused_ep8: stock path (%s)", ctx)
        if not draft:
            ROUTES.fail("fused_ep8", ctx)
        return
    ok = True
    for experts in layers:
        shared = None
        if owners is not None and ok:
            try:
                shared = _with_shared(experts, owners[id(experts)])
                # the new tensors are larger than the freed ones, which the
                # load's allocator split limit does not reuse: return them now
                torch.accelerator.empty_cache()
            except Exception as e:
                logger.warning(
                    "amd_kernels %s: %s: %s: %s",
                    SHARED,
                    experts.prefix,
                    type(e).__name__,
                    e,
                )
                ok = False
        weights = _weights(experts) if shared is None else shared.routed()
        experts.akr = FusedEp8(ctx, weights, shared)
    # whether a call shares must be decided alike on every rank
    if owners is not None and not _on_every_rank(ok):
        ROUTES.fail(SHARED, "the shared expert did not attach on every rank")
        for experts in layers:
            experts.akr.shared = None
    ctx.warm_up(first.akr.weights)
    if first.akr.shared is not None:
        # MXFP8 rows only: the routed warm-up above covers the bf16 rows
        ctx.warm_up(first.akr.shared)
    logger.info(
        "amd_kernels fused_ep8 on %d layers, fused shared expert on %d",
        len(layers),
        sum(e.akr.shared is not None for e in layers),
    )


def _context(first, shared: bool) -> Any:
    """`moe.prepare_expert_parallel` for the layers' geometry (a collective:
    every rank gets the same answer from the same static arguments); with
    `shared`, the context whose calls may also run the shared expert."""
    from amd_kernels.moe import prepare_expert_parallel

    from vllm.distributed import get_ep_group

    key = (
        first.hidden_size,
        first.intermediate_size,
        first.top_k,
        first.num_local_experts,
        shared,
    )
    if key not in _contexts:
        ep = get_ep_group()
        _contexts[key] = prepare_expert_parallel(
            ep.rank_in_group,
            ep.world_size,
            ep.cpu_group,
            torch.device("cuda", torch.accelerator.current_device_index()),
            hidden=first.hidden_size,
            inter=first.intermediate_size,
            top_k=first.top_k,
            experts_per_rank=first.num_local_experts,
            max_tokens=MAX_ROWS,
            **({"shared_expert": True} if shared else {}),
        )
    return _contexts[key]


def _params(experts) -> tuple[torch.nn.Parameter, ...]:
    return (
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
    )


def _weights(experts, shared=None) -> Any:
    """`moe.fused_ep_expert_weights` on views of the MegaMoE tensors AITER
    already shuffled (no copy); with `shared`, followed by that FP8 shared
    expert (new tensors)."""
    from amd_kernels.moe import fused_ep_expert_weights

    return fused_ep_expert_weights(
        *(p.data.view(torch.uint8) for p in _params(experts)),
        world=experts.ep_size,
        top_k=experts.top_k,
        hidden=experts.hidden_size,
        inter=experts.intermediate_size,
        shuffled=True,
        **({} if shared is None else {"shared_expert": shared}),
    )


def _shared_entries() -> str | None:
    """None when the installed amd_kernels' fused EP entries take the shared
    expert (amd-kernels#40), else the reason."""
    from amd_kernels.moe import fused_ep_expert_weights, prepare_expert_parallel

    for entry in (prepare_expert_parallel, fused_ep_expert_weights):
        if "shared_expert" not in inspect.signature(entry).parameters:
            return f"amd_kernels {entry.__name__} takes no shared expert"
    return None


def _shared_owners(model, layers) -> dict[int, Any] | str:
    """The MoE block of each layer, by `id(experts)`, where every layer's shared
    expert fits the kernel; else the first reason (all or none, decided on
    static shapes, so alike on every rank)."""
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MoE

    why = _shared_entries()
    if why is not None:
        return why
    owners = {
        id(m.experts): m
        for m in model.modules()
        if isinstance(m, DeepseekV4MoE) and getattr(m, "experts", None) is not None
    }
    seams = {
        id(layer.ffn.experts): layer
        for layer in model.modules()
        if hasattr(layer, "ffn_seam_mxfp8") and hasattr(layer.ffn, "experts")
    }
    for experts in layers:
        moe = owners.get(id(experts))
        why = "no MoE block" if moe is None else _shared_fp8(moe, check=True)
        if why is None:
            why = _codes_in(seams.get(id(experts)))
        if isinstance(why, str):
            return f"{experts.prefix}: {why}"
    return owners


def _codes_in(layer) -> str | None:
    """None when the MoE block of decoder `layer` takes MXFP8 codes on every
    call, else why not (a pool with the shared expert takes no bf16 rows): the
    stock FFN seam, where the amd_kernels seam falls back, writes them, but the
    mHC overlap seam does not, so where it may run the amd_kernels seam must
    cover its row counts."""
    from vllm.models.deepseek_v41.amd import akr_mhc
    from vllm.models.deepseek_v41.amd.mhc import MHC_OVERLAP_MAX_TOKENS

    if layer is None:
        return "no decoder layer"
    if not layer.ffn_seam_mxfp8:
        return "the MoE input is not MXFP8 codes (no MXFP8 FFN seam)"
    if layer.mhc_overlap is not None and not (
        layer.akr_mhc is not None
        and ROUTES.on("mhc_seam")
        and all(akr_mhc.seam_rows_ok(m) for m in range(1, MHC_OVERLAP_MAX_TOKENS + 1))
    ):
        return "the MoE input is not MXFP8 codes where the mHC overlap seam runs"
    return None


def _shared_fp8(moe, check: bool = False) -> tuple[torch.Tensor, ...] | str | None:
    """The block's FP8 shared expert as
    `fused_ep_expert_weights(shared_expert=...)` takes it: row-major E4M3
    `w13` [2I, H] (gate rows, then up rows), its E8M0 scales, E4M3 `w2` [H, I],
    its E8M0 scales (per 32 x 32 block or per row and 32 K); or why it does not
    fit. With `check`, None where it fits."""
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    mlp = moe.shared_experts
    if mlp is None:
        return "no shared expert"
    if (
        not isinstance(mlp.act_fn, SiluAndMulWithClamp)
        or mlp.act_fn.swiglu_limit != SHARED_SWIGLU_LIMIT
    ):
        return f"shared expert SwiGLU is not clamped at {SHARED_SWIGLU_LIMIT}"
    if mlp._gateup_scale is not None:
        return "shared gate_up is preshuffled for FP8 group scales"
    hidden, inter = moe.experts.hidden_size, moe.experts.intermediate_size
    out: list[torch.Tensor] = []
    for name, (n, k) in (
        ("gate_up_proj", (2 * inter, hidden)),
        ("down_proj", (hidden, inter)),
    ):
        stock = stock_mxfp8(getattr(mlp, name))
        if stock is None:
            return f"shared {name} is not an MXFP8 linear"
        w, scale, shuffled = stock
        if tuple(w.shape) != (n, k) or tuple(scale.shape) not in (
            (n // 32, k // 32),
            (n, k // 32),
        ):
            return (
                f"shared {name} {tuple(w.shape)} with scales "
                f"{tuple(scale.shape)}, want {(n, k)}"
            )
        if check:
            continue
        if shuffled is not None and shuffled.data_ptr() == w.data_ptr():
            # AITER's (16, 16) shuffle in place, undone as `row_major_weight`
            # does: [N/16, 16, K/32, 2, 16] is stored as [N/16, K/32, 2, 16, 16]
            w = w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4)
        out += [w.reshape(n, k).contiguous(), scale.contiguous()]
    return None if check else tuple(out)


def _with_shared(experts, moe) -> Any:
    """The layer's experts followed by its FP8 shared expert (new tensors);
    the MegaMoE parameters become views of their routed part, which holds the
    same bytes, so the old tensors are freed."""
    shared = _shared_fp8(moe)
    if not isinstance(shared, tuple):
        raise ValueError(shared)
    w = _weights(experts, shared)
    routed = w.routed()
    views = (routed.w13, routed.w13_scale, routed.w2, routed.w2_scale)
    for param, view in zip(_params(experts), views):
        old = param.data
        if view.numel() != old.numel() * old.element_size():
            raise ValueError(f"routed {tuple(view.shape)} vs MegaMoE {old.shape}")
        param.data = view.view(old.dtype).view(old.shape)
    # the MegaMoE runtimes, shared by the layers, keep the tensors they were
    # last bound to (MegaMoE rebinds them on each call): bind the views, so the
    # replaced tensors are freed
    for _, runtime in experts._runtimes:
        runtime._s1_w1 = experts.w13_weight
        runtime._s1_w1_scale = experts.w13_weight_scale
        runtime.w2 = experts.w2_weight
        runtime.w2_scale = experts.w2_weight_scale
    return w


def _on_every_rank(ok: bool) -> bool:
    """`ok` on every EP rank (a collective)."""
    import torch.distributed as dist

    from vllm.distributed import get_ep_group

    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_ep_group().cpu_group)
    return bool(flag.item())
