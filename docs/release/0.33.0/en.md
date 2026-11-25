# vLLM-MetaX v0.33.0 User Guide

[中文](/release/0.33.0/zh.md){ .md-button }

> This document is the user guide shipped with vLLM-MetaX v0.33.0, for users and delivery teams deploying large models on MetaX GPUs (MACA).
> Since v0.24.0 every release carries its own guide, all of them collected under `docs/release/`.
>
> Repository: <https://github.com/MetaX-MACA/vLLM-metax>

vLLM-MetaX is the hardware backend plugin for vLLM, following vLLM's hardware-pluggable RFCs (#11162, #19161). This document is the **quick start plus release notes** for the MetaX platform; for general vLLM usage, building from source and accuracy debugging, see the links in "Related documentation" at the end.

## Version compatibility matrix (important)

vLLM-MetaX, mcoplib (the kernel component), the MACA driver and torch are **tightly version-coupled**. Use the matching combination; mixing non-matching versions may cause build failures, accuracy problems or runtime crashes, and is not supported.

| plugin version | maca version | mcoplib version | docker image url |
| :---: | :---: | :---: | :---: |
| v0.33.0 | maca3.10.1.x | 0.4.17+gd741619.maca3.10.1.11.torch2.13 | [vllm-metax:0.33.0](https://developer.metax-tech.com/softnova/docker?package_name=vllm-metax:0.33.0-torch2.13) |

> TODO(release): the published image tag and docker link follow the actual release page.
> Complete mapping and downloads are in the [Releases table](/getting_started/quickstart.md#releases).

Dependency baseline (`requirements/`):

| Component | Version |
| :---: | :---: |
| torch | `2.13.0+metax3.10.1.3` |
| mcoplib | `0.4.17+gd741619.maca3.10.1.11.torch2.13` |
| deep_gemm | `0.5.0+maca0.0.0.0torch2.13` |
| deep_ep | `1.0.0+giteb26ed5torch2.13` |
| tilelang | `0.1.13+maca` |
| lmcache | `0.5.4+maca3.10.1.0` |
| mixl | `1.0.0+metax3.10.1.1` |
| mooncake-transfer-engine | `0.3.12+g8a49a3.d20261111.maca3.10.1.5` |
| transformers | `5.19.0` |

> Versions are taken from the `vllm_033_lli_base_032_rel31010_torch213` container `pip list`;
> the final image tag follows the actual release page.

## 1. Using vLLM-MetaX on the MetaX platform

### 1.1. Pull the image

```bash
docker pull cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.33.0-maca.ai3.10.1.x-torch2.13-py312-ubuntu22.04-amd64
```

> TODO(release): replace `x` with the final driver tag.

### 1.2. Start the container

```bash
docker run -it --net=host --uts=host --ipc=host --privileged=true --group-add video \
    --shm-size '100gb' --ulimit memlock=-1 \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    --device=/dev/dri --device=/dev/mxcd \
    -v /root/workspace:/external \
    -v /model_weights:/model_weights \
    --name vllm_metax_test \
    cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.33.0-maca.ai3.10.1.x-torch2.13-py312-ubuntu22.04-amd64
```

## 2. Environment checks

```python
import torch
print(torch.cuda.is_available())
# True
```

```bash
mx-smi
```

## 3. Quick start example

```bash
vllm serve /model_weights/Qwen/Qwen3-8B \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "/model_weights/Qwen/Qwen3-8B", "prompt": "MetaX is an AI chip company", "max_tokens": 32}'
```

## 4. Highlights of v0.33.0

- **Aligns with upstream vLLM v0.33.0** (`4ba787ec9959e566d3b587a796dff07673324da5`) and the torch 2.13 / maca3.10.1 dependency stack.
- **Qwen4Exp (Qwen3.8-Flash-Next)**: MetaX-side QSA / short-conv / PLE / hyper-connection / MTP continues; P/D (Nixl prefill/decode separation) remains maintained since v0.32.
- **DeepSeek-V4 / V4.1**: unified dsv4/dsv41 quant config; FP8, MXFP4/INT8, W4A8 DeepEP, DSpark/MTP, PCP+DCP sparse MLA paths maintained. **Parallel constraint**: `tp` must divide `o_groups` (Flash=8, Pro=16).
- **DeepEncoder**: new `LOG2E` Triton compile fix for module-level global constant restrictions (carried from dev032 `5611607b3`).
- **GPTQ / Exllama**: `_custom_ops.gptq_gemm` and `mp.py` align with the upstream v0.33 seven-argument schema (`use_v2_format`).
- **GLM-5.x / GLM5Next**: GLM series, MTP and DSpark registration maintained.
- **MiniMax-M3 / M3-VL**: FlashInfer Gemma RMSNorm, MXFP4 routed experts, video processor fixes maintained.
- **Kimi-K3**: MXFP4 MoE and CUDA-only GEMM-RS/AR disable logic revalidated for v0.33.

## 5. New and updated models

### Text / reasoning models

- **Qwen3.8-Flash-Next (Qwen4Exp)**: MetaX-adapted; MTP, P/D and VL branches covered.
- **DeepSeek-V4 / V4.1**: BF16, FP8, MXFP4/INT8, W4A8 DeepEP, MTP/DSpark, PCP+DCP entries are covered in ModelZoo.
- **GLM-5.x / GLM-5.3**: BF16 / W8A8 / FP8 entries are covered in ModelZoo.
- **MiniMax-M3 / M3-VL**: text W8A8 / MXFP8 covered; M3-VL remains `skip` until weights are available.
- **Kimi-K3**: BF16 / MXFP4 covered.
- **DeepEncoder**: the new compile fix is shipped; real-weight validation is still required.

### Multimodal models

- Qwen4Exp (VL), MiniMax-M3-VL and DeepSeek-V4-Flash-Vision-Exp (upstream-new, MetaX unverified) are registered in ModelZoo as executing or `skip` entries.

### Quantized models

- FP8, W8A8, W4A8, MXFP4/MXFP8, AWQ/GPTQ/compressed-tensors follow existing paths; GPTQ `g_idx` removal is handled and the v0.33 ABI is aligned.

## 6. Upgrade from v0.32.0 / v0.30.0

- Upstream v0.33 still exposes scale-out via `--enable-scale-out`; see the v0.30 guide section 6 for the earlier migration items.
- If you use GPTQ/Exllama, verify the plugin ABI is aligned (this release is).
- The dependency stack moved to torch 2.13 / maca3.10.1; rebuild with `requirements/maca_private.txt` instead of mixing old wheels.

## 7. MetaX vs CUDA differences

- FlashAttention: MACA remains FA2-first; FA3 only when supported geometry/capability applies.
- Sparse MLA / DSA-related paths use the MetaX DeepGEMM and sparse-indexer implementations; CUDA-only paths (NVFP4, Cutlass/DSL, SM100) do not apply.
- DeepEP / NIXL / Mooncake P/D paths are maintained as validated subsets; unverified items are marked in ModelZoo.

## 8. Known issues and workarounds

- DeepSeek-V4/V4.1 and Qwen4Exp have parallelism constraints (`tp` must divide `o_groups` / attention heads); read ModelZoo comments before configuring.
- DeepSeek-V4-Flash-Vision-Exp and MiniMax-M3-VL remain `skip`/TODO.
- Qwen3.8-Flash-Next P/D lacks batched_test dual-instance orchestration and remains `skip`.
- DeepEncoder compile fix is shipped but numerical/graph validation on real weights is still needed.

## 9. Related documentation

- [Supported models](/models/supported_models.md)
- [MACA installation guide](/getting_started/installation/maca.md)
- [vLLM official documentation](https://docs.vllm.ai/)

---

Release date: TODO(release)｜Maintenance: PDE/AI vLLM-MetaX Team
