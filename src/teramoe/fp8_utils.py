import logging
import functools
from types import SimpleNamespace
from contextlib import contextmanager

import paddle
import paddle.distributed as dist
from paddle import Tensor
from paddle.distributed.communication.group import Group

from . import deep_ep, deep_gemm
from .async_utils import AsyncLoad, async_offload, get_profile_timers, started
from .task_utils import GroupedTaskLauncher, make_batch_task_queue
from .placement import update_placement, prioritize_comm_stream

FP8_ALIGN = 128
QUANT_BLOCK_SIZE = 512

logger = logging.getLogger(__name__)

_global_previous_event = None
_global_barrier_ep_event = None


def quant_input(x: Tensor, transpose_scale: bool = False) -> tuple[Tensor, Tensor]:
    """对于 hidden_states, 在 hidden 维上使用 128 分块量化."""
    x_fp8, scale = paddle.incubate.nn.functional.fp8_quant_blockwise(
        x,
        quant_method="1x128",
        output_scale_transpose=transpose_scale,
        using_ue8m0_scale=True,
    )
    assert x_fp8.shape == x.shape
    scale_shape = [x.shape[0], x.shape[1] // QUANT_BLOCK_SIZE]
    assert scale.shape == (scale_shape[::-1] if transpose_scale else scale_shape)
    assert x_fp8.is_contiguous()
    assert scale.is_contiguous()
    return x_fp8, scale


def quant_weight(w: Tensor, transpose: bool = False) -> tuple[Tensor, Tensor]:
    """对于 weight, 在最后一维使用 128 分块量化."""
    import paddlefleet_ops
    expert_weight_list = list(w)  # quant 算子只接受 list 输入

    if transpose:
        w_fp8, scale = paddlefleet_ops.fuse_stack_transpose_fp8_quant(
            expert_weight_list,
            using_pow2_scaling=False,
            using_ue8m0_scale=True,
            output_scale_transpose=False,
        )
        assert w_fp8.shape == [w.shape[0] * w.shape[2], w.shape[1]]
        assert scale.shape == [w.shape[0] * w.shape[2], w.shape[1] // QUANT_BLOCK_SIZE]
        assert w_fp8.is_contiguous()
        assert scale.is_contiguous()
    else:
        w_fp8, scale = paddlefleet_ops.fuse_stack_fp8_quant(
            expert_weight_list,
            using_pow2_scaling=False,
            using_ue8m0_scale=True,
            output_scale_transpose=False,
        )
        assert w_fp8.shape == [w.shape[0] * w.shape[1], w.shape[2]]
        assert scale.shape == [w.shape[0] * w.shape[1], w.shape[2] // QUANT_BLOCK_SIZE]
        assert w_fp8.is_contiguous()
        assert scale.is_contiguous()

    # quant 算子输出把专家维铺平了，需要重新展开
    w_fp8 = w_fp8.reshape([w.shape[0], -1, w_fp8.shape[1]])
    scale = scale.reshape([w.shape[0], -1, scale.shape[1]])
    # ue8m0 要求 scale 最后两维 transpose
    scale = scale.transpose([0, 2, 1]).contiguous().transpose([0, 2, 1])
    return w_fp8, scale


def get_quant_weight(w: Tensor, transpose: bool = False) -> tuple[Tensor, Tensor]:
    """从预处理的 fp8_cache 中获取 weight 的量化结果, 若不存在则现场量化."""
    if transpose:
        if getattr(w, "fp8_weight_stacked_transpose", None) is not None:
            w_fp8, scale = w.fp8_weight_stacked_transpose, w.fp8_scale_stacked_transpose
            assert w_fp8.shape[-1] == w.shape[1]
            assert scale.shape[-1] == w.shape[1] // QUANT_BLOCK_SIZE
            assert w_fp8.is_contiguous()
            assert scale.is_contiguous()
            w_fp8 = w_fp8.reshape([w.shape[0], w.shape[2], w_fp8.shape[-1]])
            scale = scale.reshape([w.shape[0], w.shape[2], scale.shape[-1]])
            # TODO: scale 应该提前 transpose 吗
            scale = scale.transpose([0, 2, 1]).contiguous().transpose([0, 2, 1])
            return w_fp8, scale
    else:
        if hasattr(w, "fp8_weight_stacked"):
            w_fp8, scale = w.fp8_weight_stacked, w.fp8_scale_stacked
            assert w_fp8.shape[-1] == w.shape[2]
            assert scale.shape[-1] == w.shape[2] // QUANT_BLOCK_SIZE
            assert w_fp8.is_contiguous()
            assert scale.is_contiguous()
            w_fp8 = w_fp8.reshape([w.shape[0], w.shape[1], w_fp8.shape[-1]])
            scale = scale.reshape([w.shape[0], w.shape[1], scale.shape[-1]])
            scale = scale.transpose([0, 2, 1]).contiguous().transpose([0, 2, 1])
            return w_fp8, scale
    return quant_weight(w, transpose)


def dequant_input(x: Tensor, scale: Tensor) -> Tensor:
    if len(x) == 0:
        return paddle.empty(x.shape, dtype="bfloat16")
    return paddle.incubate.nn.functional.fused_act_dequant(x, scale)


@contextmanager
def cached_notify_guard() -> deep_ep.EventOverlap:
    """Make the calc_stream after this guard wait for notify_dispatch to finish."""
    event = deep_ep.Buffer.capture()
    try:
        yield event
    finally:
        event.current_stream_wait()


@functools.lru_cache(None)
def warning_once(*args, **kwargs):
    logger.warning(*args, **kwargs)


class TeraMoENode:
    def __init__(
        self,
        buffer: deep_ep.Buffer,
        hidden_states: Tensor,
        token_probs: Tensor,
        token_indices: Tensor,
        w_gateup: Tensor,
        w_down: Tensor,
        group: Group,
        num_experts: int,
        fp8: str,
        fp8_wgrad: bool,
        chunk_size: int,
        num_calc_sms: int,
        num_replicas: int,
        combine_overlap_ratio: float,
        activation: dict[str, int | float],
        barrier_async: bool,
        recompute_moe_gate_up: bool,
    ):
        self.buffer = buffer
        self.hidden_states = hidden_states
        self.token_probs = token_probs
        self.token_indices = token_indices
        self.w_gateup = w_gateup
        self.w_down = w_down
        self.group = group
        self.num_experts = num_experts
        self.fp8 = fp8
        self.fp8_wgrad = False
        self.chunk_size = chunk_size
        self.num_calc_sms = num_calc_sms
        self.combine_overlap_ratio = combine_overlap_ratio
        self.activation = activation
        self.barrier_async = barrier_async
        self.recompute_moe_gate_up = recompute_moe_gate_up

        # Optional backward callback bwd_hook(kind, phase), set by forward_autograd.
        # None (default) = no call at all. Only wired into _backward_fp8_bf16_wgrad(+_wait) and backward_wait:
        #   ("dispatch","pre") / ("dispatch","done") / ("combine","pre") / ("combine","post") around the backward
        #   DeepEP calls, ("experts","ready") in backward_wait once the compute stream has waited for the expert
        #   wgrad + replica grad_reduce. Other backward paths raise NotImplementedError when it is set.
        self.bwd_hook = None

        self.enable_overlap = chunk_size > 0 and self.buffer.runtime.get_num_rdma_ranks() > 1
        self.avg_tokens_per_card = token_indices.size  # seqlen * topk
        if self.enable_overlap:
            self.avg_num_tasks = int(self.avg_tokens_per_card / chunk_size + len(w_gateup) / 2)
        self.barrier_ep_event = None

        timers = get_profile_timers()
        self.dispatch_timer = timers("dispatch", use_event=True)
        self.compute_timer = timers("fusion_mlp", use_event=True)
        self.combine_timer = timers("combine", use_event=True)

        # UltraEP
        self.num_replicas = num_replicas
        self.num_dispatch_experts = num_experts + self.num_replicas * group.world_size
        self.num_permute_experts = len(w_gateup) + self.num_replicas

        # Fallback check
        if self.enable_overlap and self.num_permute_experts > 32:
            warning_once("TeraMoE: overlap mode doesn't support more than 32 experts per rank. "
                         "Fallback to serial mode.")
            self.enable_overlap = False
        if num_replicas > 0 and self.enable_overlap and not self.fp8:
            warning_once("TeraMoE: overlap mode doesn't support UltraEP with bf16. "
                         "Fallback to serial mode.")
            self.enable_overlap = False
        if self.fp8 and fp8_wgrad:
            warning_once("TeraMoE: fp8_wgrad is not supported. Fallback to bf16_wgrad.")

    def _barrier_ep_once(self):
        if self.barrier_ep_event is not None and not self.barrier_async:
            self.barrier_ep_event.synchronize()
        self.barrier_ep_event = None

    def _prepare_dispatch(self):
        # CPU should wait at the point where all ranks finished all_reduce
        global _global_barrier_ep_event
        if _global_barrier_ep_event is None:
            _global_barrier_ep_event = paddle.cuda.Event()
        self.barrier_ep_event = _global_barrier_ep_event

        # Summarize token statics. Need global all_reduce if not done in update_placement
        if self.num_replicas > 0:
            self.barrier_ep_event.record()
            max_tokens_per_card = self.global_tokens_per_expert.reshape(
                [self.group.nranks, -1]).sum(axis=1, dtype="int32").max()

        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = self.buffer.get_dispatch_layout(
            self.token_indices,
            self.num_dispatch_experts,
            async_finish=False,
            allocate_on_comm_stream=False,
        )

        self.dispatch_layout = dict(
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            is_token_in_rank=is_token_in_rank,
        )

        if not self.num_replicas > 0:
            global_tokens_per_card = num_tokens_per_expert.reshape(
                [self.group.nranks, -1]).sum(axis=1, dtype="int32")
            dist.all_reduce(global_tokens_per_card, group=self.group)
            self.barrier_ep_event.record()
            max_tokens_per_card = global_tokens_per_card.max()

        self.max_tokens_per_card = async_offload(max_tokens_per_card)

    def _dispatch(self, x: Tensor, chunk: bool = False):
        self._barrier_ep_once()

        chunk_args = dict(
            unzip_alignment=FP8_ALIGN,
            unzip_chunk_size=self.chunk_size,
        ) if chunk else {}

        (
            recv_x, recv_token_indices, recv_token_probs, tokens_per_expert, handle, event,
            *chunk_outs
        ) = self.buffer.dispatch(
            x,
            topk_idx=self.token_indices,
            topk_weights=self.token_probs,
            **self.dispatch_layout,
            async_finish=True,
            allocate_on_comm_stream=False,
            **chunk_args,
        )

        self.handle = handle
        self.tokens_per_expert = tokens_per_expert

        return recv_x, recv_token_indices, recv_token_probs, event, *chunk_outs

    def _weight_sync(self, num_sms=16):
        if self.fp8:
            (w1, w1_scale), (w2, w2_scale) = self.w_gateup_m, self.w_down_m
            _, H, I = w2.shape
            weights = (w1, w1_scale.mT, w2, w2_scale.mT)
        else:
            _, H, I = self.w_down.shape
            weights = (self.w_gateup, self.w_down)

        paddle.base.core.nvprof_nvtx_push("weight_sync")
        out, event = self.buffer.weight_sync(
            self.physical_to_logical_map, weights, self.num_replicas, H, I, num_sms,
            async_finish=True)
        paddle.base.core.nvprof_nvtx_pop()

        if self.fp8:
            w1, w1_scale, w2, w2_scale = out
            self.w_gateup_r, self.w_down_r = (w1, w1_scale.mT), (w2, w2_scale.mT)
        else:
            self.w_gateup_r, self.w_down_r = out
        return event

    def _get_replica_grads(self):
        _, I, H = self.w_down.shape
        w1_grad, w2_grad = self.buffer.get_replica_grads(self.num_replicas, H, I)

        paddle.base.core.nvprof_nvtx_push("grad_reset")
        w1_grad.zero_()
        w2_grad.zero_()
        paddle.base.core.nvprof_nvtx_pop()

        w1 = SimpleNamespace(main_grad=w1_grad)
        w2 = SimpleNamespace(main_grad=w2_grad)
        return w1, w2

    def _grad_reduce(self, num_sms=8):
        _, I, H = self.w_down.shape
        out = (ensure_wgrad(self.w_gateup), ensure_wgrad(self.w_down))

        paddle.base.core.nvprof_nvtx_push("grad_reduce")
        event = self.buffer.grad_reduce(
            self.physical_to_logical_map, out, self.num_replicas, H, I, num_sms, async_finish=True)
        paddle.base.core.nvprof_nvtx_pop()

        deep_gemm.set_num_sms(deep_gemm.get_num_sms() - num_sms)

        return event

    def _bf16_grouped_gemm(self, x, w_master, w_replica, y, transpose):
        func = (deep_gemm.m_grouped_bf16_gemm_nt_contiguous if transpose else
                deep_gemm.m_grouped_bf16_gemm_nn_contiguous)

        if w_replica is None:
            func(x, w_master, y, self.m_indices)
            return

        M = self.m_start[len(self.w_gateup)]
        func(x[:M], w_master, y[:M], self.m_indices)
        func(x[M:], w_replica, y[M:], self.m_indices_replica)

    def _bf16_gateup(self, x, y, transpose=False):
        self._bf16_grouped_gemm(x, self.w_gateup, self.w_gateup_r, y, transpose)

    def _bf16_down(self, x, y, transpose=False):
        self._bf16_grouped_gemm(x, self.w_down, self.w_down_r, y, transpose)

    def _fp8_grouped_gemm(self, x, scale, w_master, w_replica, y):
        if w_replica is None:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous((x, scale), w_master, y, self.m_indices)
            return

        M = self.m_start[len(self.w_gateup)]
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (x[:M], scale[:M].T.contiguous().T), w_master, y[:M], self.m_indices)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (x[M:], scale[M:].T.contiguous().T), w_replica, y[M:], self.m_indices_replica)

    def _fp8_gateup(self, x, scale, y):
        self._fp8_grouped_gemm(x, scale, self.w_gateup_m, self.w_gateup_r, y)

    def _fp8_down(self, x, scale, y):
        self._fp8_grouped_gemm(x, scale, self.w_down_m, self.w_down_r, y)

    def _gen_cpu_layout(self):
        ks_cpu, m_start = [], [0]
        for n in self.tokens_per_expert:
            ks_cpu.append((n + FP8_ALIGN - 1) // FP8_ALIGN * FP8_ALIGN)
            m_start.append(m_start[-1] + ks_cpu[-1])
        self.ks_cpu = ks_cpu
        self.m_start = m_start

    def _gen_m_indices(self):
        self.m_indices = deep_gemm.gen_m_indices(
            self.tokens_per_expert_gpu, self.m_start[-1], FP8_ALIGN)
        if self.num_replicas > 0:
            E = len(self.w_gateup)
            M = self.m_start[E]
            self.m_indices, self.m_indices_replica = self.m_indices[:M], self.m_indices[M:] - E

    def forward(self):
        """Forward dispatch, compute and combine.

        This function has no input/output, as the inputs are set at node initialization,
        and the output is hold util the user calls forward_wait.
        """
        # 本次 dispatch 必须在上一次 combine 结束之后才能调用, 避免 allocator 频繁查询 event
        if _global_previous_event is not None:
            _global_previous_event.synchronize()

        paddle.base.core.nvprof_nvtx_push("teramoe_forward")
        self.dispatch_timer.start()
        self.w_gateup_m = self.w_gateup_r = self.w_down_m = self.w_down_r = None

        if self.num_replicas > 0:
            paddle.base.core.nvprof_nvtx_push("update_placement")
            self.token_probs, self.token_indices, self.physical_to_logical_map, expert_loads = (
                update_placement(self.group, self.token_probs, self.token_indices,
                                 self.num_experts, self.num_replicas))
            self.global_tokens_per_expert = expert_loads
            paddle.base.core.nvprof_nvtx_pop()

        if self.enable_overlap:
            if self.fp8:
                self._forward_fp8()
            else:
                self._forward_bf16()
        else:
            self._forward_serial()

        paddle.base.core.nvprof_nvtx_pop()

    def _forward_bf16(self):
        ########################### DISPATCH FORWARD ###########################

        self._prepare_dispatch()

        (
            recv_x, recv_token_indices, recv_token_probs, event, unzipped_tokens, unzipped_probs,
            atomic_to_zip, zip_to_atomic, num_valid_topk, task_queue
        ) = self._dispatch(self.hidden_states, chunk=True)

        del self.hidden_states
        self.unzipped_probs = unzipped_probs
        self.zip_to_atomic = zip_to_atomic

        ############################# GEMM FORWARD #############################

        w_gateup, w_down = self.w_gateup, self.w_down
        H, I = w_gateup.shape[1], w_down.shape[1]
        num_recv_tokens = len(recv_x)
        num_unzipped_tokens = len(unzipped_tokens)

        o1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
        o2 = paddle.empty([num_unzipped_tokens, I], dtype="bfloat16")
        o3 = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
        zipped_out = paddle.empty([num_recv_tokens, H], dtype="bfloat16")

        token_done = paddle.zeros([num_recv_tokens], dtype="int32")
        zip_done = paddle.zeros([num_recv_tokens], dtype="int32")

        funcs = [
            lambda task_idx: deep_gemm.bf16_chunk_gemm_nn(
                unzipped_tokens, w_gateup, o1, task_queue, task_idx),
            lambda task_idx: deep_gemm.chunk_weighted_swiglu(
                o1, unzipped_probs, o2, task_queue, task_idx, self.chunk_size, **self.activation),
            lambda task_idx: deep_gemm.bf16_chunk_gemm_nn(o2, w_down, o3, task_queue, task_idx),
            lambda task_idx: deep_gemm.chunk_zip(
                o3, zipped_out, atomic_to_zip, zip_to_atomic, recv_token_indices, num_valid_topk,
                token_done, zip_done, task_queue, task_idx, self.chunk_size)
        ]

        task_launcher = GroupedTaskLauncher(
            funcs, len(task_queue), event, self.combine_overlap_ratio, self.avg_num_tasks)

        deep_gemm.set_num_sms(self.num_calc_sms)
        task_launcher.run_dispatch_overlap()
        self.dispatch_timer.stop()

        deep_gemm.set_num_sms(0)
        with started(self.compute_timer):
            task_launcher.run_compute()

        ############################# COMBINE FORWARD ##############################

        with cached_notify_guard() as event:
            out, _, event = self.buffer.combine(
                zipped_out, self.handle, async_finish=True, previous_event=event,
                allocate_on_comm_stream=False, zip_done=zip_done)

            deep_gemm.set_num_sms(self.num_calc_sms)
            self.combine_timer.start()
            task_launcher.run_combine_overlap()

        self.o1 = None if self.recompute_moe_gate_up else o1
        self.out = out
        self.combine_done_event = event

        ################################ WGRAD #################################

        self._gen_cpu_layout()
        async_load = AsyncLoad()
        self.grouped_layout, self.m_start_gpu, self.tokens_per_expert_gpu = async_load(
            self.ks_cpu, self.m_start, self.tokens_per_expert, dtype="int32")

        # 提前为 wgrad 恢复顺序
        ordered_to_atomic = paddle.empty([num_unzipped_tokens], dtype="int32")
        deep_gemm.sort_map(zip_to_atomic, self.m_start_gpu, num_unzipped_tokens, None,
                           ordered_to_atomic)
        self.x = deep_gemm.token_gather(unzipped_tokens, ordered_to_atomic)

        # 开启重计算时, x/o1/probs 均使用 ordered 序, zip_to_atomic 需改写成 zip_to_ordered
        if self.recompute_moe_gate_up:
            atomic_to_ordered = paddle.empty([num_unzipped_tokens + 1], dtype="int32").scatter_(
                ordered_to_atomic, paddle.arange(num_unzipped_tokens, dtype="int32"))
            self.zip_to_atomic = atomic_to_ordered.gather(zip_to_atomic.flatten()).reshape(
                zip_to_atomic.shape)  # only hit slots are valid
            self.unzipped_probs = deep_gemm.token_gather(
                self.unzipped_probs.unsqueeze(1), ordered_to_atomic).squeeze(1)

    def _forward_fp8(self):
        ########################### DISPATCH FORWARD ###########################

        self._prepare_dispatch()

        self.w_gateup_m = get_quant_weight(self.w_gateup, transpose=True)
        self.w_down_m = get_quant_weight(self.w_down, transpose=True)

        if self.num_replicas > 0:
            # weight_sync is on the same stream with dispatch and has nothing to overlap.
            # Use more SMs to make it as fast as possible
            self._weight_sync(self.buffer.num_sms)
            prioritize_comm_stream()

        hidden_states = quant_input(self.hidden_states)
        del self.hidden_states

        ########## DISPATCH ###########

        (
            recv_x, recv_token_indices, recv_token_probs, event, unzipped_tokens, unzipped_probs,
            atomic_to_zip, zip_to_atomic, num_valid_topk, task_queue
        ) = self._dispatch(hidden_states, chunk=True)

        unzipped_tokens, unzipped_scale = unzipped_tokens
        unzipped_x = (unzipped_tokens, unzipped_scale.T)

        del hidden_states
        self.unzipped_x = unzipped_x
        self.unzipped_probs = unzipped_probs
        self.zip_to_atomic = zip_to_atomic
        self.recv_token_indices = recv_token_indices

        ############################# GEMM FORWARD #############################

        num_recv_tokens = len(recv_x[0])
        num_unzipped_tokens = len(unzipped_tokens)
        _, I, H = self.w_down.shape

        o1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
        o2_fp8 = paddle.empty([num_unzipped_tokens, I], dtype="float8_e4m3fn")
        o2_scale = paddle.empty([I // QUANT_BLOCK_SIZE, num_unzipped_tokens], dtype="int32").T
        o3 = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
        zipped_out = paddle.empty([num_recv_tokens, H], dtype="bfloat16")

        token_done = paddle.zeros([num_recv_tokens], dtype="int32")
        zip_done = paddle.zeros([num_recv_tokens], dtype="int32")

        funcs = [
            lambda task_idx: deep_gemm.fp8_chunk_gemm_nt(
                unzipped_x, self.w_gateup_m, o1, task_queue, task_idx, self.w_gateup_r),
            lambda task_idx, end=None: deep_gemm.chunk_weighted_swiglu(
                o1, unzipped_probs, o2_fp8,
                task_queue if end is None else task_queue[task_idx:end],
                task_idx if end is None else -1,
                self.chunk_size, **self.activation, o2_scales=o2_scale),
            lambda task_idx: deep_gemm.fp8_chunk_gemm_nt(
                (o2_fp8, o2_scale), self.w_down_m, o3, task_queue, task_idx, self.w_down_r),
            lambda task_idx, end=None: deep_gemm.chunk_zip(
                o3, zipped_out, atomic_to_zip, zip_to_atomic, recv_token_indices, num_valid_topk,
                token_done, zip_done,
                task_queue if end is None else task_queue[task_idx:end],
                task_idx if end is None else -1,
                self.chunk_size),
        ]

        task_launcher = GroupedTaskLauncher(
            funcs, len(task_queue), event, self.combine_overlap_ratio, self.avg_num_tasks)

        deep_gemm.set_num_sms(self.num_calc_sms)
        task_launcher.run_dispatch_overlap()
        self.dispatch_timer.stop()

        deep_gemm.set_num_sms(0)
        with started(self.compute_timer):
            task_launcher.run_compute()

        ########################### COMBINE FORWARD ############################

        with cached_notify_guard() as event:
            out, _, event = self.buffer.combine(
                zipped_out, self.handle, async_finish=True, previous_event=event,
                allocate_on_comm_stream=False, zip_done=zip_done)

            deep_gemm.set_num_sms(self.num_calc_sms)
            self.combine_timer.start()
            task_launcher.run_combine_overlap()

        self.out = out
        self.combine_done_event = event

        ################################ WGRAD #################################

        self._gen_cpu_layout()
        async_load = AsyncLoad()
        self.grouped_layout, self.m_start_gpu, self.tokens_per_expert_gpu = async_load(
            self.ks_cpu, self.m_start, self.tokens_per_expert, dtype="int32")

        self.ordered_to_zip = paddle.empty([num_unzipped_tokens], dtype="int32")
        self.ordered_to_atomic = paddle.empty_like(self.ordered_to_zip)
        deep_gemm.sort_map(zip_to_atomic, self.m_start_gpu, num_unzipped_tokens,
                           self.ordered_to_zip, self.ordered_to_atomic)

        # 提前为 bf16_wgrad 恢复顺序
        if self.recompute_moe_gate_up:
            del o1
            self.unzipped_x = (
                deep_gemm.token_gather(self.unzipped_x[0], self.ordered_to_atomic),
                deep_gemm.token_gather(self.unzipped_x[1].contiguous(),
                                       self.ordered_to_atomic).T.contiguous().T)
        else:
            self.o1 = deep_gemm.token_gather(o1, self.ordered_to_atomic)
        self.unzipped_probs = deep_gemm.token_gather(
            self.unzipped_probs.unsqueeze(1), self.ordered_to_atomic).squeeze(1)
        self.recv_token_indices = self.recv_token_indices.cast("int32")

    def _forward_serial(self):
        """Simple fallback for intranode."""
        ########################### DISPATCH FORWARD ###########################

        self._prepare_dispatch()

        hidden_states = quant_input(self.hidden_states) if self.fp8 else self.hidden_states
        del self.hidden_states

        recv_x, recv_token_indices, recv_token_probs, event = self._dispatch(hidden_states)

        ########## METADATA ###########

        E, I, H = self.w_down.shape
        if self.fp8:
            self.w_gateup_m = get_quant_weight(self.w_gateup, transpose=True)
            self.w_down_m = get_quant_weight(self.w_down, transpose=True)

        self._gen_cpu_layout()
        async_load = AsyncLoad()
        self.grouped_layout, self.tokens_per_expert_gpu = async_load(
            self.ks_cpu, self.tokens_per_expert, dtype="int32")
        self._gen_m_indices()

        task_queue_np = make_batch_task_queue(self.tokens_per_expert)
        async_load.wait()

        event.current_stream_wait()
        self.dispatch_timer.stop()
        self.compute_timer.start()

        del hidden_states
        recv_token_indices = recv_token_indices.cast("int32")
        self.recv_token_indices = recv_token_indices

        ############################# GEMM FORWARD #############################

        event = self._weight_sync() if self.num_replicas > 0 else None

        if self.fp8:
            recv_x, recv_scale = recv_x
        else:
            recv_scale = None

        with paddle.amp.auto_cast(False):
            x, rowmap, unzipped_probs, x_scale = paddle.nn.functional.moe_permute(
                recv_x, recv_scale, recv_token_indices, recv_token_probs,
                padding_alignment=FP8_ALIGN, num_experts=self.num_permute_experts,
                tokens_per_expert=self.tokens_per_expert, using_ue8m0_scale=True)

        del recv_x, recv_scale
        event.current_stream_wait() if self.num_replicas > 0 else ()
        num_unzipped_tokens = len(x)

        if self.fp8:
            o1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
            x_scale = x_scale.T.contiguous().T  # moe_permute outputs non-transposed scale
            self._fp8_gateup(x, x_scale, o1)

            o2_fp8 = paddle.empty([num_unzipped_tokens, I], dtype="float8_e4m3fn")
            o2_scale = paddle.empty([I // QUANT_BLOCK_SIZE, num_unzipped_tokens], dtype="int32").T
            deep_gemm.chunk_weighted_swiglu(
                o1, unzipped_probs, o2_fp8, async_load(task_queue_np), task_idx=-1,
                chunk_size=FP8_ALIGN, **self.activation, o2_scales=o2_scale)
            self.o1 = None if self.recompute_moe_gate_up else o1
            del o1

            o3 = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
            self._fp8_down(o2_fp8, o2_scale, o3)

            del o2_fp8, o2_scale
        else:
            o1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
            self._bf16_gateup(x, o1)

            o2 = paddle.empty([num_unzipped_tokens, I], dtype="bfloat16")
            deep_gemm.chunk_weighted_swiglu(
                o1, unzipped_probs, o2, async_load(task_queue_np), task_idx=-1,
                chunk_size=FP8_ALIGN, **self.activation)
            self.o1 = None if self.recompute_moe_gate_up else o1
            del o1

            o3 = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
            self._bf16_down(o2, o3)
            del o2

        ########################### COMBINE FORWARD ###########################

        with paddle.amp.auto_cast(False):
            zipped_out, _ = paddle.nn.functional.moe_unpermute(
                o3, rowmap, recv_token_indices, unzipped_probs,
                total_zipped_tokens=len(recv_token_indices), num_experts=self.num_permute_experts)
        del o3

        self.compute_timer.stop()
        self.combine_timer.start()

        with cached_notify_guard() as event:
            out, _, event = self.buffer.combine(
                zipped_out, self.handle, async_finish=True, previous_event=event,
                allocate_on_comm_stream=False)

        self.unzipped_probs = unzipped_probs
        self.x = (x, x_scale) if self.fp8 else x
        self.rowmap = rowmap
        self.out = out
        self.combine_done_event = event

    def forward_wait(self) -> Tensor:
        """Wait for combine to finish and return the combined result."""
        global _global_previous_event
        _global_previous_event = self.combine_done_event
        out = self.out
        self.combine_done_event.current_stream_wait()
        self.combine_timer.stop()
        self.tokens_per_card_max_mean_ratio = (
            self.max_tokens_per_card.item() / self.avg_tokens_per_card)
        del self.out, self.combine_done_event, self.max_tokens_per_card
        del self.w_gateup_m, self.w_gateup_r, self.w_down_m, self.w_down_r
        return out

    def backward(self, dout: Tensor):
        """Backward dispatch, compute, combine and wgrad.

        This function accepts one input, and has no output in the same way as forward.
        """
        if self.bwd_hook is not None and not (
                self.enable_overlap and self.fp8 and not self.fp8_wgrad):
            raise NotImplementedError(
                "TeraMoE bwd_hook is only wired into _backward_fp8_bf16_wgrad (enable_overlap, fp8, "
                f"not fp8_wgrad); got enable_overlap={self.enable_overlap} fp8={self.fp8} "
                f"fp8_wgrad={self.fp8_wgrad}.")

        paddle.base.core.nvprof_nvtx_push("teramoe_backward")
        dist.all_reduce(paddle.empty([1], dtype="int32"), group=self.group)
        self.barrier_ep_event = _global_barrier_ep_event
        self.barrier_ep_event.record()
        self.w_gateup_m = self.w_gateup_r = self.w_down_m = self.w_down_r = None

        # 重计算 gateup 与 dispatch 进行 overlap, 需要提前准备好 weight
        if self.recompute_moe_gate_up:
            if self.fp8:
                self.w_gateup_m = get_quant_weight(self.w_gateup, transpose=True)
                self.w_down_m = get_quant_weight(self.w_down, transpose=True)
            if self.num_replicas > 0:
                self._barrier_ep_once()
                self._weight_sync(self.buffer.num_sms).current_stream_wait()

        self._barrier_ep_once()

        if self.enable_overlap:
            if self.fp8:
                self._backward_fp8_bf16_wgrad(dout)
            else:
                self._backward_bf16(dout)
        else:
            self._backward_serial(dout)
        # nvtx pop on wait

    def _backward_bf16(self, dout: Tensor):
        ############################# COMBINE BACKWARD #############################

        # 本来 dispatch 反向应该用 cache_mode, 但目前 cache_mode 无法计算 atomic_to_zip/zip_to_atomic,
        # 因此只能像前向一样再跑一遍, 会浪费一定的通信带宽
        (
            _, recv_token_indices, recv_token_probs, event, do3, _, atomic_to_zip_bwd,
            zip_to_atomic_bwd, num_valid_topk, task_queue
        ) = self._dispatch(dout, chunk=True)

        del self.token_indices, self.token_probs, self.dispatch_layout

        ############################## GEMM BACKWARD ###############################

        w_gateup, w_down = self.w_gateup, self.w_down
        H, I = w_gateup.shape[1], w_down.shape[1]
        num_recv_tokens = len(recv_token_probs)
        num_unzipped_tokens = len(do3)

        if self.recompute_moe_gate_up:
            deep_gemm.set_num_sms(self.num_calc_sms)
            self._gen_m_indices()
            self.o1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
            deep_gemm.m_grouped_bf16_gemm_nn_contiguous(self.x, w_gateup, self.o1, self.m_indices)

        dx = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
        do1 = paddle.empty([num_unzipped_tokens, 2 * I], dtype="bfloat16")
        do2 = paddle.empty([num_unzipped_tokens, I], dtype="bfloat16")
        o2_bwd = paddle.empty([num_unzipped_tokens, I], dtype="bfloat16")
        drecv_x = paddle.empty([num_recv_tokens, H], dtype="bfloat16")
        drecv_probs = paddle.zeros_like(recv_token_probs)  # 无效位预先填0

        token_done = paddle.zeros([num_recv_tokens], dtype="int32")
        zip_done = paddle.zeros([num_recv_tokens], dtype="int32")

        funcs = [
            lambda task_idx: deep_gemm.bf16_chunk_gemm_nt(do3, w_down, do2, task_queue, task_idx),
            lambda task_idx: deep_gemm.chunk_weighted_swiglu_grad(
                self.o1, self.unzipped_probs, do2, o2_bwd, do1, drecv_probs,
                atomic_to_zip_bwd, self.zip_to_atomic, recv_token_indices, task_queue, task_idx,
                self.chunk_size, **self.activation),
            lambda task_idx: deep_gemm.bf16_chunk_gemm_nt(do1, w_gateup, dx, task_queue, task_idx),
            lambda task_idx: deep_gemm.chunk_zip(
                dx, drecv_x, atomic_to_zip_bwd, zip_to_atomic_bwd, recv_token_indices,
                num_valid_topk, token_done, zip_done, task_queue, task_idx, self.chunk_size),
        ]

        task_launcher = GroupedTaskLauncher(
            funcs, len(task_queue), event, self.combine_overlap_ratio)

        deep_gemm.set_num_sms(self.num_calc_sms)
        task_launcher.run_dispatch_overlap()

        deep_gemm.set_num_sms(0)
        task_launcher.run_compute()

        ############################ DISPATCH BACKWARD #############################

        dhidden_states, dtoken_probs, event = self.buffer.combine(
            drecv_x, self.handle, drecv_probs, async_finish=True, allocate_on_comm_stream=False,
            zip_done=zip_done)

        deep_gemm.set_num_sms(self.num_calc_sms)
        task_launcher.run_combine_overlap()

        del self.o1, self.unzipped_probs, self.zip_to_atomic
        self.input_grads = (dhidden_states, dtoken_probs)
        self.combine_done_event = event

        ################################## WGRAD ###################################

        paddle.base.core.nvprof_nvtx_push("wgrad")

        ordered_to_atomic = paddle.empty([num_unzipped_tokens], dtype="int32")
        deep_gemm.sort_map(zip_to_atomic_bwd, self.m_start_gpu, num_unzipped_tokens, None,
                           ordered_to_atomic)

        do1_wgrad = deep_gemm.token_gather(do1, ordered_to_atomic)
        o2_wgrad = deep_gemm.token_gather(o2_bwd, ordered_to_atomic)
        do3_wgrad = deep_gemm.token_gather(do3, ordered_to_atomic)

        bf16_weight_grad(self.x, do1_wgrad, w_gateup, self.ks_cpu, self.grouped_layout)
        bf16_weight_grad(o2_wgrad, do3_wgrad, w_down, self.ks_cpu, self.grouped_layout)

        paddle.base.core.nvprof_nvtx_pop()

    def _backward_fp8(self, dout: Tensor):
        raise NotImplementedError

    def _backward_fp8_bf16_wgrad(self, dout: Tensor):
        ########################### COMBINE BACKWARD ###########################

        deep_gemm.set_num_sms(self.num_calc_sms)
        E, I, H = self.w_down.shape

        # 非 chunk 模式, 可以使用 cache mode, 发送 BF16
        if self.bwd_hook is not None:
            self.bwd_hook("dispatch", "pre")
        with cached_notify_guard() as event:
            recv_dout, _, _, _, _, event = self.buffer.dispatch(
                dout, handle=self.handle, async_finish=True, previous_event=event,
                allocate_on_comm_stream=False)

            if self.recompute_moe_gate_up:
                self._gen_m_indices()
                self.o1 = paddle.empty([len(self.unzipped_x[0]), 2 * I], dtype="bfloat16")
                self._fp8_gateup(*self.unzipped_x, self.o1)

        self.recv_dout = recv_dout
        self.dispatch_done_event = event

        if self.recompute_moe_gate_up:
            self.x = dequant_input(*self.unzipped_x)
        else:
            self._gen_m_indices()
            self.x = deep_gemm.token_gather(
                self.unzipped_x[0], self.ordered_to_atomic, self.unzipped_x[1])
        del self.unzipped_x

        self.rowmap = deep_gemm.gen_rowmap(self.recv_token_indices, self.tokens_per_expert_gpu)

    def _backward_fp8_bf16_wgrad_wait(self):
        E, I, H = self.w_down.shape
        REPLICA = self.num_replicas > 0
        M = self.m_start[E]

        self.w_gateup_m = get_quant_weight(self.w_gateup)
        self.w_down_m = get_quant_weight(self.w_down)

        if REPLICA:
            w_gateup_replica_grad, w_down_replica_grad = self._get_replica_grads()

        self.dispatch_done_event.current_stream_wait()
        del self.dispatch_done_event
        if self.bwd_hook is not None:
            self.bwd_hook("dispatch", "done")

        ############################ GEMM BACKWARD #############################

        if REPLICA:
            # FP8 重计算需等待所有 replica 完成, 否则会被第二次 weight_sync 覆盖
            if self.recompute_moe_gate_up:
                dist.all_reduce(paddle.empty([1], dtype="int32"), group=self.group)
            event = self._weight_sync()

        deep_gemm.set_num_sms(0)

        do3, do3_fp8, do3_scale = deep_gemm.token_scatter(
            self.recv_dout, self.rowmap, self.tokens_per_expert_gpu, len(self.o1), FP8_ALIGN,
            quant=True)
        del self.recv_dout

        event.current_stream_wait() if REPLICA else ()

        ########## DOWN_GRAD ###########

        recv_indices = self.recv_token_indices
        num_zipped_tokens = len(recv_indices)
        num_unzipped_tokens = self.m_start[-1]

        do2 = paddle.empty([num_unzipped_tokens, I], dtype="bfloat16")
        self._fp8_down(do3_fp8, do3_scale.T, do2)
        del do3_fp8, do3_scale

        ######### SWIGLU_GRAD ##########

        do1, dprobs, o2, do1_fp8, do1_scale = deep_gemm.weighted_swiglu_grad(
            self.o1, self.unzipped_probs, do2, **self.activation, inplace=True, quant=True)
        del self.o1, do2, self.unzipped_probs

        if not REPLICA:
            bf16_weight_grad(self.x, do1, self.w_gateup, self.ks_cpu, self.grouped_layout)
            bf16_weight_grad(o2, do3, self.w_down, self.ks_cpu, self.grouped_layout)
            del self.x, do1, o2, do3

        ######### GATEUP_GRAD ##########

        dx = paddle.empty([num_unzipped_tokens, H], dtype="bfloat16")
        self._fp8_gateup(do1_fp8, do1_scale.T, dx)
        del do1_fp8, do1_scale

        drecv_x, drecv_probs = paddle.nn.functional.moe_unpermute(
            dx, self.rowmap, recv_indices, dprobs, total_zipped_tokens=num_zipped_tokens,
            num_experts=self.num_permute_experts)
        del dx, self.rowmap, dprobs

        ########################## DISPATCH BACKWARD ###########################

        if self.bwd_hook is not None:
            self.bwd_hook("combine", "pre")
        dhidden_states, dtoken_probs, event = self.buffer.combine(
            drecv_x, self.handle, drecv_probs, async_finish=True, allocate_on_comm_stream=False)

        self.input_grads = (dhidden_states, dtoken_probs)
        self.combine_done_event = event
        if self.bwd_hook is not None:
            self.bwd_hook("combine", "post")

        ################################ WGRAD #################################

        # Use wgrad overlap only when UltraEP balancing is enabled. This is because wgrad is
        # usually too slow to overlap and increases much peak memory in unbalanced cases
        if REPLICA:
            paddle.base.core.nvprof_nvtx_push("wgrad")
            deep_gemm.set_num_sms(self.num_calc_sms)
            bf16_weight_grad(self.x[:M], do1[:M], self.w_gateup, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(self.x[M:], do1[M:], w_gateup_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            bf16_weight_grad(o2[:M], do3[:M], self.w_down, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(o2[M:], do3[M:], w_down_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            paddle.base.core.nvprof_nvtx_pop()

            self.combine_done_event = self._grad_reduce(self.buffer.num_sms)

    def _backward_serial(self, dout: Tensor):
        ########################### COMBINE BACKWARD ###########################

        recv_dout, _, _, _, _, event = self.buffer.dispatch(
            dout, handle=self.handle, async_finish=True, allocate_on_comm_stream=False)

        if self.fp8:
            x, scale = self.x
        else:
            x = self.x
        del self.x

        E, I, H = self.w_down.shape
        REPLICA = self.num_replicas > 0
        M = self.m_start[E]

        if self.recompute_moe_gate_up:
            self.o1 = paddle.empty([len(x), 2 * I], dtype="bfloat16")
            deep_gemm.set_num_sms(self.num_calc_sms)
            if self.fp8:
                self._fp8_gateup(x, scale, self.o1)
            else:
                self._bf16_gateup(x, self.o1)
            deep_gemm.set_num_sms(0)

        if REPLICA:
            w_gateup_replica_grad, w_down_replica_grad = self._get_replica_grads()

        if self.fp8:
            self.w_gateup_m = get_quant_weight(self.w_gateup)
            self.w_down_m = get_quant_weight(self.w_down)

        event.current_stream_wait()

        ############################ GEMM BACKWARD #############################

        # NOTES: FP8 重计算用的是 t, 反向用的是 n, 所以要再同步一次 weight, BF16 则不用重发
        ws_overlap = REPLICA and (self.fp8 or not self.recompute_moe_gate_up)
        if ws_overlap:
            if self.recompute_moe_gate_up:
                dist.all_reduce(paddle.empty([1], dtype="int32"), group=self.group)
            event = self._weight_sync()

        if H % QUANT_BLOCK_SIZE == 0:
            prioritize_comm_stream() if ws_overlap else ()
            do3, do3_fp8, do3_scale = deep_gemm.token_scatter(
                recv_dout, self.rowmap, self.tokens_per_expert_gpu, len(self.o1), FP8_ALIGN,
                quant=self.fp8 is not None)
            assert self.fp8 or (do3_fp8 is None and do3_scale is None)
        else:
            assert not self.fp8
            do3, _, _, _ = paddle.nn.functional.moe_permute(
                recv_dout, None, self.recv_token_indices,
                paddle.empty_like(self.recv_token_indices, dtype="float32"),  # placeholder
                padding_alignment=FP8_ALIGN, num_experts=self.num_permute_experts,
                tokens_per_expert=self.tokens_per_expert)
        del recv_dout

        event.current_stream_wait() if ws_overlap else ()

        if self.fp8:
            do2 = paddle.empty([len(do3), I], dtype="bfloat16")
            self._fp8_down(do3_fp8, do3_scale.T, do2)
            del do3_fp8, do3_scale

            do1, dprobs, o2, do1_fp8, do1_scale = deep_gemm.weighted_swiglu_grad(
                self.o1, self.unzipped_probs, do2, **self.activation, inplace=True, quant=True)
            del self.o1, do2, self.unzipped_probs

            bf16_weight_grad(o2[:M], do3[:M], self.w_down, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(o2[M:], do3[M:], w_down_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            del o2, do3

            x_dequant = dequant_input(x, scale)
            del x, scale
            bf16_weight_grad(x_dequant[:M], do1[:M], self.w_gateup, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(x_dequant[M:], do1[M:], w_gateup_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            del x_dequant, do1

            event = self._grad_reduce() if REPLICA else None

            dx = paddle.empty([len(do1_fp8), H], dtype="bfloat16")
            self._fp8_gateup(do1_fp8, do1_scale.T, dx)
            del do1_fp8, do1_scale
        else:
            do2 = paddle.empty([len(do3), I], dtype="bfloat16")
            self._bf16_down(do3, do2, transpose=True)

            do1, dprobs, o2, _, _ = deep_gemm.weighted_swiglu_grad(
                self.o1, self.unzipped_probs, do2, **self.activation, inplace=True)
            del self.o1, do2, self.unzipped_probs

            bf16_weight_grad(x[:M], do1[:M], self.w_gateup, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(x[M:], do1[M:], w_gateup_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            bf16_weight_grad(o2[:M], do3[:M], self.w_down, self.ks_cpu[:E],
                             self.grouped_layout[:E])
            bf16_weight_grad(o2[M:], do3[M:], w_down_replica_grad, self.ks_cpu[E:],
                             self.grouped_layout[E:]) if REPLICA else ()
            del x, o2, do3

            event = self._grad_reduce() if REPLICA else None

            dx = paddle.empty([len(do1), H], dtype="bfloat16")
            self._bf16_gateup(do1, dx, transpose=True)
            del do1

        ########################## DISPATCH BACKWARD ###########################

        drecv_x, drecv_probs = paddle.nn.functional.moe_unpermute(
            dx, self.rowmap, self.recv_token_indices, dprobs,
            total_zipped_tokens=len(self.recv_token_indices), num_experts=self.num_permute_experts)
        del dx, dprobs

        event.current_stream_wait() if REPLICA else ()
        deep_gemm.set_num_sms(0)

        with cached_notify_guard() as event:
            dhidden_states, dtoken_probs, event = self.buffer.combine(
                drecv_x, self.handle, drecv_probs, async_finish=True, previous_event=event,
                allocate_on_comm_stream=False)

        self.input_grads = (dhidden_states, dtoken_probs)
        self.combine_done_event = event

    def backward_wait(self) -> [Tensor, Tensor]:
        """Wait for combine to finish and return the combined result."""
        if self.enable_overlap:
            if self.fp8:
                self._backward_fp8_bf16_wgrad_wait()
        paddle.base.core.nvprof_nvtx_pop()

        global _global_previous_event
        _global_previous_event = self.combine_done_event
        input_grads = self.input_grads
        self.combine_done_event.current_stream_wait()
        del self.input_grads, self.combine_done_event
        del self.w_gateup_m, self.w_gateup_r, self.w_down_m, self.w_down_r
        # The current stream has now waited for combine_done_event, which with replicas is the
        # grad_reduce event (_backward_fp8_bf16_wgrad_wait sets it last), so the master wgrad (current stream) and the
        # replica grads summed into main_grad (comm stream) are ordered before anything recorded on it from here.
        if self.bwd_hook is not None:
            self.bwd_hook("experts", "ready")
        return input_grads


def ensure_wgrad(w: Tensor) -> Tensor:
    attr = "main_grad" if hasattr(w, "main_grad") else "grad"
    grad = getattr(w, attr)
    if grad is None:
        grad = paddle.zeros(w.shape, dtype="float32")
        setattr(w, attr, grad)
    return grad


def bf16_weight_grad(x, dy, weight, ks_cpu, grouped_layout):
    grad = ensure_wgrad(weight)
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(x, dy, grad, ks_cpu, grouped_layout, grad)


def fp8_weight_grad(x, dy, weight, ks_cpu, grouped_layout):
    grad = ensure_wgrad(weight)
    deep_gemm.k_grouped_fp8_gemm_tn_contiguous(x, dy, grad, ks_cpu, grouped_layout, grad)
