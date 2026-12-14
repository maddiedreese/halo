# Faster full-parameter Qwen3-4B training on one GPU

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @maddiedreese
- Branch of the public fork that holds the final code: qwen3-single-gpu

## What changed and why

I packed sequences in Halo's offline GRPO trainer so the GPU could skip padding.
I scored only answer tokens. When memory allowed, I saved intermediate results to avoid recomputing them.
I ran independent gradient calculations in parallel and combined gradient scaling with the AdamWBF16 update.

## Result

I measured **2.2670× the training throughput** of stock Halo! Both batch sizes passed Halo's input and loss checks.

| Batch | Stock samples/s/GPU | Optimized samples/s/GPU | Speedup |
| --- | ---: | ---: | ---: |
| 1 | 5.38 | 10.2 | 1.901× |
| 8 | 9.47 | 25.6 | 2.703× |
| Geometric mean | 7.14 | 16.2 | **2.2670×** |

I used one RTX PRO 6000, a 6144-token completion limit, seed 42 and 100 steps per launch.
Halo measured three interleaved repeats per side after warmup and calculated speedups before rounding.

In a separate batch 1 test, I reconstructed selected weight gradients exactly and compressed Adam's moments losslessly.
With a 24 GiB budget, I finished 500 steps 16.1% sooner than unrestricted stock and cut peak GPU allocation by 33.05%.
Including loading and shutdown, the process finished 8.88% sooner.

[Run log](artifacts/qwen3-4b/score.log) · [Raw result](artifacts/qwen3-4b/result.json) · [Interactive writeup](https://huggingface.co/spaces/maddiedreese/halo-qwen3-4b)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

This command measures batch 1. I used both batch sizes for the 2.2670× result.
I budgeted 3 minutes per run on one RTX PRO 6000 in Halo 1.3.1.
I used a fresh `REF_ROOT` for each checkout and left `HALO_QWEN3_HOST_MOMENTS` unset.

## What it builds on

I used the [Halo reference recipe](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/blob/40b436560ca83a8dba36114c22ab3c66e43f6d5e/ultrachat.jsonl).
I adapted [Transformers](https://github.com/huggingface/transformers) and reused [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) routines credited in part to [Unsloth](https://github.com/unslothai/unsloth) and Yanning Chen.
I used [PyTorch](https://github.com/pytorch/pytorch), [FlashAttention 4](https://github.com/Dao-AILab/flash-attention), [Triton](https://github.com/triton-lang/triton) and [cuBLASLt](https://docs.nvidia.com/cuda/cublas/).
[NeuZip](https://arxiv.org/abs/2410.20650) and [ZipServ](https://arxiv.org/abs/2603.17435) informed exponent separation. I used [NVIDIA's scheduling guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/) to plan GPU work.

## Limits

At batch 8, peak GPU allocation rose from 31.4 to 46.2 GiB.
I imposed the 24 GiB budget on a 96 GB GPU. With that budget, steps over 900 tokens averaged 1.64% longer than stock.

## Acknowledgment

- Rules read and accepted by: @maddiedreese, 2026-12-09
