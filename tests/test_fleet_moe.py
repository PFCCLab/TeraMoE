import os
import sys
import argparse

import paddle
import paddle.distributed as dist
from paddle.distributed import fleet
import paddle.nn.functional as F

paddle.empty([32, 1024, 1024, 1024], "uint8")
paddle.set_printoptions(linewidth=200)

import teramoe
import teramoe.fused_a2a as teramoe_fused_a2a

# use develop paddlefleet
FLEET_PATH = os.path.realpath("../../erniebot_test_speed/third_party/PaddleFleet/src")
sys.path.insert(0, FLEET_PATH)
import paddlefleet
assert paddlefleet.__path__[0] == os.path.join(FLEET_PATH, "paddlefleet"), (
    f"Unexpected paddlefleet path: {paddlefleet.__path__[0]}")
from paddlefleet.process_groups_config import ProcessGroupCollection
from paddlefleet.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from paddlefleet.tensor_parallel.random import model_parallel_cuda_manual_seed
from paddlefleet.trainer.plugins.timer import Timers
from paddlefleet.training.global_vars import set_profile_timers
from paddlefleet.transformer.activations import situ
from paddlefleet.transformer.mlp import MLPSublayersSpec
from paddlefleet.transformer.moe import MoELayer, MoESublayers
import paddlefleet.transformer.moe.fused_a2a as fleet_fused_a2a
from paddlefleet.transformer.transformer_config import TransformerConfig

SEQLEN = 16384
NUM_COMM_SMS = 52
USE_FP8 = False
USE_FP8_WGRAD = False
USE_SONIC_MOE = False
USE_SITU = False
RECOMPUTE_GATEUP = False
CHUNK_SIZE = 4096
NUM_REPLICAS = 0
LONG_RUN = 0


def initialize_fleet():
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    strategy = fleet.DistributedStrategy()
    strategy.hybrid_configs = {
        "sharding_degree": world_size,
        "pp_degree": 1,
        "sep_degree": 1,
        "cp_degree": 1,
        "dp_degree": 1,
        "ep_degree": world_size,
        "mp_degree": 1,
        "order": [
            "sharding",
            "moe_sharding",
            "pp",
            "sep",
            "cp",
            "dp",
            "ep",
            "mp",
        ],
    }
    paddlefleet.training.initialize.initialize_fleet(strategy=strategy)
    model_parallel_cuda_manual_seed(rank)
    group = ProcessGroupCollection.use_mpu_process_groups()
    return group


class TeraMoELayer(MoELayer):
    def fusion_moe_forward(
        self,
        hidden_states: paddle.Tensor,
        probs: paddle.Tensor,
        routing_map: paddle.Tensor,
        combine_overlap_handle: dict,
        topk_weights: paddle.Tensor | None = None,
        topk_indices: paddle.Tensor | None = None,
    ):
        hidden_states = self._project_to_latent(hidden_states)

        hidden_states = teramoe.forward_autograd(
            hidden_states,
            topk_weights,
            topk_indices,
            self.grouped_gemm_experts,
            self.num_experts,
            self.moe_group,
            combine_overlap_handle,
            self,
            self._activation_type,
            fp8=self.config.fp8,
            fp8_wgrad=USE_FP8_WGRAD,
            use_ue8m0=self.config.use_ue8m0,
            chunk_size=CHUNK_SIZE,
            num_replicas=NUM_REPLICAS,
        )

        if self.use_latent_moe:
            if self.latent_norm is not None:
                hidden_states = self.latent_norm(hidden_states)
            hidden_states = self.fc2_latent_proj(hidden_states)

        return hidden_states


def run_layer(moe_layer, hidden_states, out_grad, profile=None, timers=None):
    # 如果在 moe_router.py 里给 bias 加了随机不均衡, 每次 run 需要使用相同的随机顺序
    paddle.cuda.manual_seed(0)

    if USE_FP8:
        moe_layer.fp8_quant_weight(batch_mode=True)

    # warmup
    hidden_states = hidden_states.detach()
    hidden_states.stop_gradient = False
    # 真实情况下传入的 hs 是经过 norm 的, 不是 leaf 节点, 这里用 clone 模拟 norm
    with paddle.amp.auto_cast(enable=True, dtype="bfloat16"):
        out, _ = moe_layer(hidden_states.clone())
    out.backward(out_grad)

    weight_grads = [
        moe_layer.grouped_gemm_experts.weight1.grad,
        moe_layer.grouped_gemm_experts.weight2.grad,
        moe_layer.shared_experts.up_gate_proj.weight.grad,
        moe_layer.shared_experts.down_proj.weight.grad,
    ]
    for t in weight_grads:
        t.zero_()
    # 让 test 充分 overlap, 暴露出 overlap 可能存在的问题
    dist.all_reduce(paddle.empty([1]))

    # test
    hidden_states = hidden_states.detach()
    hidden_states.stop_gradient = False
    mem_0 = paddle.cuda.memory_allocated()
    with paddle.amp.auto_cast(enable=True, dtype="bfloat16"):
        out, _ = moe_layer(hidden_states.clone())
    mem_1 = paddle.cuda.memory_allocated()
    out.backward(out_grad)

    if profile is None:
        active_mem = mem_1 - mem_0 - out.nbytes
        return out, hidden_states.grad, *weight_grads, active_mem

    if timers is not None:
        for timer in timers.timers.values():
            timer.reset()

    if LONG_RUN:
        print("LONG_RUN", profile, "-" * 80)
        return run_layer_long(moe_layer, hidden_states)

    # profile
    paddle.base.core.nvprof_nvtx_push(profile)

    for i in range(10):
        hidden_states = hidden_states.detach()
        hidden_states.stop_gradient = False
        hidden_states_t = hidden_states.clone()

        dist.all_reduce(paddle.empty([1]))
        paddle.base.core.nvprof_nvtx_push("forward")
        with paddle.amp.auto_cast(enable=True, dtype="bfloat16"):
            out, _ = moe_layer(hidden_states_t)
        paddle.base.core.nvprof_nvtx_pop()

        dist.all_reduce(paddle.empty([1]))
        paddle.base.core.nvprof_nvtx_push("backward")
        out.backward(out_grad)
        paddle.base.core.nvprof_nvtx_pop()

    paddle.base.core.nvprof_nvtx_pop()


def run_layer_long(moe_layer, hidden_states):
    """长跑模式, 每次用不同的输入, 制造一定的路由波动."""
    events = [paddle.cuda.Event(enable_timing=True) for _ in range(3)]

    for i in range(LONG_RUN):
        hidden_states = paddle.randn_like(hidden_states)
        hidden_states.stop_gradient = False
        hidden_states_t = hidden_states.clone()
        out_grad = paddle.randn_like(hidden_states)

        dist.all_reduce(paddle.empty([1]))
        events[0].record()

        with paddle.amp.auto_cast(enable=True, dtype="bfloat16"):
            out, _ = moe_layer(hidden_states_t)

        # 把所有完成 rank 完成才视为完成, 因为在多层网络里只有一层的所有 rank 完成才能进入下一层
        dist.all_reduce(paddle.empty([1]))
        events[1].record()

        out.backward(out_grad)

        dist.all_reduce(paddle.empty([1]))
        events[2].record()

        paddle.device.synchronize()
        fwd_time = events[0].elapsed_time(events[1])
        bwd_time = events[1].elapsed_time(events[2])
        row = [i + 1, fwd_time, bwd_time]
        if isinstance(moe_layer, TeraMoELayer):
            row.append(teramoe.comm_manager.tokens_per_card_max_mean_ratio)
        print(*row, sep="\t")


def cosine_similarity(x, y, rowwise):
    """计算 [-1.0, 1.0] 之间的 cos 相似性, 比 atol/rtol 更能衡量梯度的相对误差."""
    if not rowwise:
        x, y = x.flatten(), y.flatten()
    # 需要 double 精度, 否则可能算出 >1.0
    cos = F.cosine_similarity(x.float64(), y.float64(), axis=-1, eps=0)
    if rowwise:
        cos = cos.min()
    return float(cos)


def check(fleet_out, teramoe_out):
    names = ["out", "hs_grad", "w1_grad", "w2_grad", "shared_w1_grad", "shared_w2_grad", "mem"]
    ok = True
    for name, ref, tgt in zip(names, fleet_out, teramoe_out):
        if name == "mem":
            print(f"mem: rc={RECOMPUTE_GATEUP:d} ref={ref/2**30:.3f} tgt={tgt/2**30:.3f}")
            continue
        diff = (ref.float() - tgt.float()).abs()
        avg, max = float(diff.mean()), float(diff.max())
        if max == 0:
            print(f"{name}: 0.0")
        elif ((USE_FP8 and USE_FP8_WGRAD and name.startswith("w")) or
              (USE_SITU and name == "hs_grad") or
              (NUM_REPLICAS > 0 and not name.startswith("shared"))):
            cos = cosine_similarity(ref, tgt, rowwise=not name.startswith("w"))
            print(f"{name}: avg={avg:e} max={max:e} cos={cos:.6f}")
            ok = ok and cos > 0.999
        else:
            print(f"{name}: avg={avg:e} max={max:e}")
            ok = False
    return ok


def main():
    group = initialize_fleet()
    fleet_fused_a2a.configure_buffer(NUM_COMM_SMS)

    config = TransformerConfig(
        hidden_size=4096,
        moe_intermediate_size=2048,  # for both routed and shared experts
        gated_linear_unit=True,
        # moe_latent_size=2048,
        latent_moe_use_norm=True,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=6,
        topk_method="noaux_tc",
        moe_token_dispatcher_type="deepep",
        fp8="e4m3" if USE_FP8 else None,
        fp8_wgrad=False,
        use_ue8m0=True,
        moe_topk_fusion=True,
        routing_map_fusion=True,
        sigmoid_gate_fusion=True,
        moe_expert_fusion=True,
        moe_shared_expert_overlap=True,
        using_sonic_moe=USE_SONIC_MOE,
        hidden_act=situ if USE_SITU else F.silu,
        # activation_func_clamp_value=1.0,
        situ_glu_fusion=True,
        situ_glu_plain_fusion=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        recompute_granularity="selective",
        recompute_modules=["moe_gate_up"] if RECOMPUTE_GATEUP else [],
    )

    mlp_spec = MLPSublayersSpec(
        up_gate_proj=ColumnParallelLinear,
        down_proj=RowParallelLinear,
    )

    hidden_states = paddle.randn([1, SEQLEN, config.hidden_size], dtype="bfloat16")
    out_grad = (paddle.randn(hidden_states.shape) * 0.02).cast("bfloat16")

    ############################### FLEET LAYER ################################

    moe_layer = MoELayer(config, MoESublayers(mlp_spec), group)
    moe_layer = paddle.amp.decorate(moe_layer, level="O2", dtype="bfloat16")
    state_dict = moe_layer.state_dict()

    print("-" * 80)
    print("moe_layer:", moe_layer)
    for name, param in moe_layer.named_parameters():
        print("param:", name, list(param.shape), param.dtype.name.lower())
    print("-" * 80)

    fleet_out = run_layer(moe_layer, hidden_states, out_grad)

    # sonicmoe 很多 layout 和 teramoe 不一样, 没法比, 因此跑完就返回
    if USE_SONIC_MOE:
        del fleet_out
        dist.barrier()
        paddle.base.core.nvprof_start()

        for i in range(2):
            run_layer(moe_layer, hidden_states, out_grad, profile="fleet")

        dist.barrier()
        paddle.base.core.nvprof_stop()
        return

    fleet_fused_a2a._buffer = None
    dist.barrier()

    ############################## TERAMOE LAYER ###############################

    moe_layer = TeraMoELayer(config, MoESublayers(mlp_spec), group)
    moe_layer = paddle.amp.decorate(moe_layer, level="O2", dtype="bfloat16")
    moe_layer.set_state_dict(state_dict)

    teramoe_out = run_layer(moe_layer, hidden_states, out_grad)

    teramoe_fused_a2a._buffer = None
    dist.barrier()

    ok = check(fleet_out, teramoe_out)
    del fleet_out, teramoe_out

    ################################# PROFILE ##################################

    timers = Timers()
    set_profile_timers(timers)
    timer_names = ["dispatch", "fusion_mlp", "combine"]

    paddle.base.core.nvprof_start()

    # fleet
    moe_layer = MoELayer(config, MoESublayers(mlp_spec), group)
    moe_layer = paddle.amp.decorate(moe_layer, level="O2", dtype="bfloat16")
    moe_layer.set_state_dict(state_dict)

    for i in range(2):
        run_layer(moe_layer, hidden_states, out_grad, profile="fleet", timers=timers)

    print(timers.log(timer_names, LONG_RUN or 10))
    fleet_fused_a2a._buffer = None
    dist.barrier()

    # teramoe
    moe_layer = TeraMoELayer(config, MoESublayers(mlp_spec), group)
    moe_layer = paddle.amp.decorate(moe_layer, level="O2", dtype="bfloat16")
    moe_layer.set_state_dict(state_dict)

    for i in range(2):
        run_layer(moe_layer, hidden_states, out_grad, profile="teramoe", timers=timers)

    print(timers.log(timer_names, LONG_RUN or 10))
    dist.barrier()
    paddle.base.core.nvprof_stop()

    print("PASSED" if ok else "FAILED")
    ok_list = []
    dist.all_gather_object(ok_list, ok)
    assert all(ok_list), f"First failed rank: {ok_list.index(False)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp8", action="store_true", help="Use fp8")
    parser.add_argument("--fp8-wgrad", action="store_true", help="Use fp8 wgrad")
    parser.add_argument("--sonic-moe", action="store_true", help="Use sonic moe for baseline")
    parser.add_argument("--situ", action="store_true", help="Use situ")
    parser.add_argument("--recompute-gateup", action="store_true",
                        help="Recompute gate_up_proj for o1 in backward")
    parser.add_argument("--chunk-size", type=int, default=4096,
                        help="Specify number of tokens per task")
    parser.add_argument("--replicas", type=int, default=0,
                        help="Specify replica experts per rank for UltraEP")
    parser.add_argument("--long-run", type=int, default=0, help="Specify long-run steps")
    parser.add_argument("args", nargs="*", help="Unused args")
    args = parser.parse_args()

    USE_FP8 = args.fp8
    USE_FP8_WGRAD = args.fp8_wgrad
    USE_SONIC_MOE = args.sonic_moe
    USE_SITU = args.situ
    RECOMPUTE_GATEUP = args.recompute_gateup
    CHUNK_SIZE = args.chunk_size
    NUM_REPLICAS = args.replicas
    LONG_RUN = args.long_run

    # 不使用 sonicmoe 时, 可以去掉 barrier_ep; sonicmoe 则因为 jit 太慢了不能去掉
    if not USE_SONIC_MOE:
        os.environ["FLEET_MOE_EP_BARRIER_ASYNC"] = "1"

    main()
