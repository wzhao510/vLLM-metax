# vLLM-MetaX v0.33.0 使用指导手册

[English](/release/0.33.0/en.md){ .md-button }

> 本文是 vLLM-MetaX v0.33.0 版本随版发布的用户指导手册，面向在 MetaX GPU（MACA）上部署大模型的用户与交付团队。
> 从 v0.24.0 起，每个发布版本都会附一份对应的指导手册，统一记录在 `docs/release/` 下。
>
> 仓库地址：<https://github.com/MetaX-MACA/vLLM-metax>

vLLM-MetaX 是 vLLM 的硬件后端插件（plugin），遵循 vLLM 的硬件可插拔 RFC（#11162、#19161），以插件形式接入上游 vLLM。本文是 MetaX 平台上的**快速上手与版本说明**，通用 vLLM 用法、从源码构建、精度调测等深入内容请参考文末「相关文档」中的对应链接。

## 版本兼容矩阵（重要）

vLLM-MetaX、mcoplib（内核组件）、MACA 驱动、torch 四者**版本强耦合**，请严格使用匹配组合，混用非对应版本可能导致编译失败、精度异常或运行期崩溃，且不保证可支持。

| plugin version | maca version | mcoplib version | docker image url |
| :---: | :---: | :---: | :---: |
| v0.33.0 | maca3.10.1.x | 0.4.17+gd741619.maca3.10.1.11.torch2.13 | [vllm-metax:0.33.0](https://developer.metax-tech.com/softnova/docker?package_name=vllm-metax:0.33.0-torch2.13) |

> TODO(发布): 发布镜像 tag 与 docker 链接以实际发布页为准。
> 完整版本映射与镜像下载见 [Releases 总表](/getting_started/quickstart.md#releases)。

本版本的依赖基线（`requirements/`）：

| 组件 | 版本 |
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

> 版本采集自 `vllm_033_lli_base_032_rel31010_torch213` 容器实测 `pip list`；
> 最终发布镜像 tag 仍以实际发布页为准。

## 1. 在 Metax 平台上使用 vLLM-MetaX

### 1.1. 拉取镜像

```bash
docker pull cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.33.0-maca.ai3.10.1.x-torch2.13-py312-ubuntu22.04-amd64
```

> TODO(发布): tag 中的 `x` 与最终驱动版本以发布页为准。

### 1.2. 启动容器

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

## 2. 环境检查

```python
import torch
print(torch.cuda.is_available())
# True
```

```bash
mx-smi
```

## 3. 运行示例

```bash
vllm serve /model_weights/Qwen/Qwen3-8B \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "/model_weights/Qwen/Qwen3-8B", "prompt": "MetaX 是一家", "max_tokens": 32}'
```

## 4. v0.33.0 本版本重点新特性

- **同步上游 vLLM v0.33.0**：对齐 v0.33.0 基线（`4ba787ec9959e566d3b587a796dff07673324da5`）及 torch 2.13 / maca3.10.1 依赖栈。
- **Qwen4Exp（Qwen3.8-Flash-Next）**：保留 QSA / short-conv / PLE / hyper-connection / MTP 的 MetaX 侧实现；v0.32 起补 P/D（Nixl prefill/decode 分离）入口；本版本继续维护 `qsa_indexer`、MMA score 相关 kernel 与 CUDA graph warmup 路径。
- **DeepSeek-V4 / V4.1**：统一 dsv4 / dsv41 量化配置；FP8、MXFP4、INT8、W4A8 DeepEP、DSpark / MTP、PCP + DCP 稀疏 MLA 路径继续维护。**并行约束提醒**：`tp` 必须整除 checkpoint `o_groups`（Flash=8、Pro=16），否则会在 profile_run 阶段报除零/维度错误。
- **DeepEncoder**：新增 `LOG2E` Triton 编译修复，解决新 Triton 编译器对 module-level 全局常量引用限制导致的 deepencoder 编译失败（对应 dev032 `5611607b3`，已带到 v0.33）。
- **GPTQ / Exllama**：`_custom_ops.gptq_gemm` 与 `registry/linear_kernels/mp.py` 对齐上游 v0.33 新 7 参签名（`use_v2_format`），避免 GPTQ/Exllama 模型在 v0.33 调用参数不匹配。
- **GLM-5.x / GLM5Next**：GLM 系列与 MTP / DSpark 注册路径随基线维护；`glm5next` 独立模型目录提供 acc / MTP 修复。
- **MiniMax-M3 / M3-VL**：FlashInfer Gemma RMSNorm、MXFP4 routed experts、视觉/视频 processor 修复继续维护。
- **Kimi-K3**：MXFP4 量化 MoE 与 GEMM-RS/AR CUDA 专属路径禁用逻辑随 v0.33 复核。
- **性能与默认值**：source-packed / masked INT8 / Mooncake early-ready 等开关沿用 `VLLM_METAX_*` 环境变量；Maca 平台默认关闭 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`。

## 5. 新增与更新的模型

### 文本 / 推理模型

- **Qwen3.8-Flash-Next（Qwen4Exp）**：MetaX 全面适配，支持 MTP、P/D 与视觉分支。
- **DeepSeek-V4 / V4.1**：BF16、FP8、MXFP4 / INT8、W4A8 DeepEP、MTP / DSpark、PCP + DCP 配置已进入 ModelZoo 覆盖。
- **GLM-5.x / GLM-5.3**：BF16 / W8A8 / FP8 配置在 ModelZoo 中均有条目；GLM5Next 继续维护。
- **MiniMax-M3 / M3-VL**：文本 W8A8 / MXFP8 已覆盖；M3-VL 依赖权重同步后去掉 skip。
- **Kimi-K3**：BF16 / MXFP4 已覆盖。
- **DeepEncoder**：新的编译修复随本版本带上，需按真实 DeepEncoder 权重跑测确认。

### 多模态模型

- Qwen4Exp（VL）、MiniMax-M3-VL、DeepSeek-V4-Flash-Vision-Exp（上游新增，MetaX 未验证）已在 ModelZoo 以执行或 skip 条目登记。

### 量化模型支持

- FP8、W8A8、W4A8、MXFP4 / MXFP8、AWQ / GPTQ / compressed-tensors 沿既有实现；GPTQ `g_idx` 破坏性变更在 v0.30 已处理，本版本继续使用 v0.33 新签名。

## 6. 从 v0.32.0 / v0.30.0 升级迁移

- 上游 v0.33 仍以 `--enable-scale-out` 打开 scale-out 端点；原入口/环境变量迁移事项请参考 v0.30 手册第 6 节。
- 如果升级前使用 GPTQ / Exllama 模型，请确认插件与新签名一致（本版本已对齐）。
- 依赖栈升级为 torch 2.13 / maca3.10.1 后，旧容器内预编译 wheel 不可混用，请按 `requirements/maca_private.txt` 重建。

## 7. Metax 与 CUDA 的差异

- FlashAttention：MACA 侧仍以 FA2 为主；FA3 仅在对应能力与几何条件满足时启用。
- 稀疏 MLA / DSA-related：依赖 DeepGEMM 与稀疏 indexer 的 MACA 实现；CUDA 专属（如 NVFP4、Cutlass/DSL、SM100 路径）不适用。
- DeepEP / NIXL / Mooncake：P/D 与传输栈以 MetaX 侧已验证子集为准，未验证项目见 ModelZoo 注释。

## 8. 已知问题与规避

- DeepSeek-V4/V4.1 与 Qwen4Exp 有并行约束：`tp` 需整除各自 `o_groups` / attention heads，配置前先看 ModelZoo 注释。
- DeepSeek-V4-Flash-Vision-Exp、MiniMax-M3-VL 权重或 MetaX 适配仍未完成，ModelZoo 中为 skip/TODO。
- Qwen3.8-Flash-Next P/D 当前 batched_test 脚本未做双实例编排，仍为 skip。
- DeepEncoder 编译修复随版带上，但真实权重数值与图模式仍需跑测。

## 9. 相关文档

- [支持的模型](/models/supported_models.md)
- [MACA 安装指南](/getting_started/installation/maca.md)
- [vLLM 官方文档](https://docs.vllm.ai/)

---

发布日期：TODO(发布)｜维护：PDE/AI vLLM-MetaX 团队
