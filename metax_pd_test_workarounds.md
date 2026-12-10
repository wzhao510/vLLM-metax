# auto_pd_test 三个测试失败：Workaround 与待修复问题总结

环境：vllm-metax 0.32 镜像 / MACA Runtime 3.10.x / numpy 2.2.6 / mcpy 12.0.0 / 8×64GB GPU（0–3 与 4–7 各一个 NUMA 节点，组内 MX1 互联）。

## 一览表

| 测试 | 报错现象 | 根因 | Workaround | 需要谁修 |
|---|---|---|---|---|
| `lmcache/test_lmcache_mp.py` | `import cupy` 崩溃（np.float_ / AxisError / NZERO 等不存在） | mcpy 12.0.0（CuPy 12）按 numpy 1.x 写的，与镜像里的 numpy 2.2.6 不兼容 | 用 `numpy2_compat/sitecustomize.py` shim 补齐缺失符号，经 PYTHONPATH 注入 | 沐曦发布适配 numpy 2 的 mcpy 14.x（匹配 MACA 3.10.x 构建后缀） |
| `mooncake/test_mooncake_1p2d_tp2.py` | `cudaIpcOpenMemHandle failed: peer access is not supported`，transfer engine 返回 -1 | MACA 运行时：进程用 CUDA_VISIBLE_DEVICES 藏卡后，打不开源 GPU 的 IPC 句柄（错误码 217） | 所有进程看见全部卡，把本组要用的卡排在可见列表最前面 | 沐曦修复 `mcIpcOpenMemHandle` 的可见性限制 |
| `lmcache/test_kv_share_lmcache.py` | 首个请求后 EngineCore 崩溃：`memory violation(0x4)` in `calculate_cdf_kernel` | Qwen3-4B 的 generation_config.json 默认 top_p=0.95/top_k=20，触发 MACA 采样内核越界 | 请求里显式加 `top_p=1.0`（或启动加 `--generation-config vllm`） | 沐曦修复 mcPytorch 的 `calculate_cdf_kernel` 越界 bug |

---

## 1. test_lmcache_mp.py —— mcpy 与 numpy 2 冲突

### 报错现象

LMCache MP 模式会拉起 `lmcache server` 子进程，其中 `GPUCacheContext.__init__()` 里 `import cupy`，随后连环报：

```
AttributeError: np.float_ was removed in the NumPy 2.0 release
AttributeError: module 'numpy' has no attribute 'AxisError' / 'NZERO' / 'obj2sctype' ...
ModuleNotFoundError: numpy.lib.index_tricks / numpy.compat ...
```

注意：普通 vLLM 推理用 PyTorch，不碰 CuPy，**只有 LMCache MP 这条路径会触发**。

### 根因

- mcpy 12.0.0 是 CuPy 12 的沐曦移植版，代码按 **numpy 1.x** 的符号名写的；镜像里却是 **numpy 2.2.6**，这些符号被删除/改名/私有化了。
- **不能靠降级 numpy 解决**：ml_dtypes 0.7.0、tvm_ffi、xgrammar 是按 numpy 2 的 C-API 编译的，且元数据声明 `numpy>=2.0`。降到 1.26 会直接报 C-API 版本错误（0x12 vs 0x11）。
- 即：一边是 vLLM 0.32 上游栈锁死 numpy 2，一边是沐曦基础设施 mcpy 12 只认 numpy 1，冲突在 Python 属性查找层（不涉及 C-API 硬检查，所以 shim 有效）。

### Workaround（已验证可用）

用 shim 文件 `/workspace/vllm/code/src/auto_pd_test/numpy2_compat/sitecustomize.py`，在解释器启动时给 numpy 2.2.6 补回 CuPy 12 引用的 36 个符号（标量别名、NaN/Inf/NZERO 等常量、AxisError 等异常类、obj2sctype/safe_eval 等被删函数的重实现、numpy.lib.* 私有化子模块别名、numpy.compat stub 模块等）。

使用方式（关键：**子进程要能继承 PYTHONPATH**，所以加在 pytest 命令前即可）：

```bash
cd /workspace/vllm/code/src/auto_pd_test
PYTHONPATH=/workspace/vllm/code/src/auto_pd_test/numpy2_compat \
pytest lmcache/test_lmcache_mp.py -v -s
```

自检 shim 是否生效：

```bash
PYTHONPATH=/workspace/vllm/code/src/auto_pd_test/numpy2_compat \
python3 -c "import cupy; print(cupy.__version__); print(cupy.arange(8).sum().get())"
# 预期: 12.0.0 ... 28
```

### 需要反馈给沐曦的问题

**发布适配 numpy 2 的 mcpy（14.x，CuPy 13.3+ 起原生兼容 numpy 2），且构建后缀必须匹配当前运行时 MACA 3.10.x。**

- mcpy 不在 pip 源上（`pip index versions mcpy` 无结果），只走 S3 tarball + `mxmap-install.sh`，路径形如：
  `.../maca-mcpy-{VER}+b{MACA_VER}-linux-x86_64.tar.xz`
- 之前拿到的 `maca-mcpy-14.2.0+b3.9.0.6` 后缀是 3.9 的，**不能用在 3.10 运行时上**，需要 `+b3.10.x` 的构建。

**装上官方 numpy2 兼容版后，shim 必须清理**，避免污染环境：

```bash
rm -rf /workspace/vllm/code/src/auto_pd_test/numpy2_compat
# 检查并移除 shell 配置里可能残留的 PYTHONPATH 注入
grep -rn numpy2_compat ~/.bashrc ~/.zshrc /opt/conda/etc/conda/activate.d 2>/dev/null
# 不带 shim 验证
python3 -c "import cupy; print(cupy.__version__); print(cupy.arange(4).sum().get())"
```

---

## 2. test_mooncake_1p2d_tp2.py —— 藏卡导致跨卡 IPC 失败

### 报错现象

请求返回空字符串。decoder 日志：

```
ERROR [mooncake_connector.py:2405] pulling kv_caches ... failed: Mooncake transfer engine returned -1
ERROR [scheduler.py:3417] Failing 1 request(s) due to KV load failure
```

prefiller 日志（36 个 KV region 全部失败）：

```
E ... maca_transport.cpp:915] MacaTransport: cudaIpcOpenMemHandle failed:
    peer access is not supported between these two devices
```

### 根因（已用诊断脚本定位）

诊断脚本 `.diagnose_maca_peer_access.py`（直接 ctypes 调 `libmcruntime.so`，复刻 Mooncake 的句柄打开路径）实测：

| 场景 | 结果 |
|---|---|
| 8 卡全可见，任意两卡互开句柄（含 flags=1，即 Mooncake 用的 lazy peer 标志） | 全部 OK |
| 进程只可见自己的卡，去开**其它卡**的句柄 | 全部 **217 peer access is not supported**（flags=0/1 都一样） |
| 同卡（0→0），即使藏卡 | OK |

结论：**MACA 运行时在"源 GPU 不在本进程可见集里"时，无法映射它的 IPC 句柄**。与硬件拓扑无关（`mx-smi topo -m` 显示 MX1/SYS 互联正常，全可见时跨 NUMA 也能成功）。Mooncake 的 MacaTransport 恰好依赖这个调用，所以原来 `0,1 / 2,3 / 4,5` 的分组写法必败。

### Workaround（已验证通过）

**不藏卡，只调顺序**：每个进程看见全部 GPU，把自己要用的卡排在列表最前面——vLLM 的 TP rank 0/1 取可见列表的前两项。

`test_mooncake_1p2d_tp2.py` 里只改 3 行：

```python
p_env["CUDA_VISIBLE_DEVICES"]  = "0,1,2,3,4,5,6,7"   # prefiller → 落在 0,1
d1_env["CUDA_VISIBLE_DEVICES"] = "2,3,0,1,4,5,6,7"   # decoder1  → 落在 2,3
d2_env["CUDA_VISIBLE_DEVICES"] = "4,5,0,1,2,3,6,7"   # decoder2  → 落在 4,5
```

注意两点：

- **末尾的 6,7 可以删掉**（没人用），但源卡 0,1 必须在每个 decoder 的可见集里，且各组自己的卡必须排最前。
- 不需要 `MACA_MPS_MODE`（各组用卡不相交）；`gpu-memory-utilization` 保持 0.85 即可，不用降。
- 对比：`lmcache/test_lmcache_1p2d_tp2.py` 用 `"0,1"` 藏卡也能过，因为它走 **nixl/UCX** 传输（`UCX_TLS=maca_ipc,maca_copy,tcp`），不经过 Mooncake 的 `mcIpcOpenMemHandle` 路径——这不是矛盾，是两条传输路径的差异。

### 需要反馈给沐曦的问题

**`mcIpcOpenMemHandle` 不应受 CUDA_VISIBLE_DEVICES 过滤影响。** 标准 CUDA 语义下，只要两卡 P2P 可达，就允许映射任意物理 GPU 的 IPC 句柄；当前 MACA 3.10.x 在源卡不可见时直接返回 217，迫使上层放弃 GPU 分组隔离。

证据可直接附诊断输出：同一进程 8 卡全可见时 56/56 跨卡对全部成功；仅把可见集缩到本组卡后，跨卡全部返回 217，同卡仍成功。

---

## 3. test_kv_share_lmcache.py —— 采样内核越界导致引擎崩溃

### 报错现象

pytest 里两次请求都 `Connection error`，最终 `warm 端没有返回任何内容`。真正的病根在 vLLM 实例日志里（LMCache 的 KV 存储其实是成功的）：

```
[MXC][E]memory violation(0x4): memory access offset is negative, out of bounds, or misaligned in kernel
[MCR][E] ... trapping: kernelName: calculate_cdf_kernel<128,64,...> ... trapType: Memory Violation(0x4)
CUDA error: an illegal memory access was encountered
terminate called after throwing an instance of 'c10::AcceleratorError'
```

时序：LMCache 存完 KV cache → 采样时 `calculate_cdf_kernel` 越界 → EngineCore 进程死亡 → 后续请求全是 Connection error。

### 根因

- `calculate_cdf_kernel` 是 **top_p（核采样）算累积分布（CDF）、找截断点**的 GPU kernel，编译在 mcPytorch（MetaX 版 PyTorch）的算子库里，属框架算子层，不是驱动本身（驱动里的 `mx_trapProcess.cpp` 只是报告者）。
- 触发条件：`Qwen3-4B` 的 `generation_config.json` 自带 `top_p=0.95, top_k=20`，vLLM 默认（`--generation-config auto`）会把它继承为默认采样参数。测试请求只设了 `temperature=0.0`，**没覆盖 top_p/top_k**，于是 CDF 截断路径被调起，在 MACA 上越界。
- 与 LMCache、与 Mooncake 都无关，是独立的采样内核 bug。

### Workaround（方案 A 已验证通过，2 个用例全 PASS）

**方案 A（请求级，改动最小）**：`query_completions_and_measure_ttft` 里加一行：

```python
response = client.completions.create(
    model=model_id,
    prompt=prompt,
    temperature=0.0,
    top_p=1.0,        # 新增：关闭核采样裁剪，跳过 calculate_cdf_kernel
    max_tokens=128,
)
```

**方案 B（启动级，全局忽略模型推荐采样参数）**：vllm 启动命令加 `--generation-config vllm`。此时未指定的字段用 vLLM 内置默认：`temperature=1.0`、`top_p=1.0`、`top_k=0`（关闭）。本测试请求里显式传了 `temperature=0.0`，所以 A/B 等价。

补充说明：`top_k` 不在 OpenAI 标准请求体里，如需显式传要用 `extra_body={"top_k": ...}`；`generation_config.json` 是 HF 格式，两处字段名不同属正常。

另外，日志里大量 `LMCache DEBUG:` 是脚本自己设的 `LMCACHE_LOG_LEVEL="DEBUG"`（lmcache 服务与两个 vLLM 实例都有），只是日志更详细，与失败无关；不需要时改成 `INFO` 即可。

### 需要反馈给沐曦的问题

**mcPytorch 的 `calculate_cdf_kernel` 存在越界访问（memory violation 0x4）**，在 Qwen3-4B（36 层、词表 151k 量级）+ top_p=0.95/top_k=20 的采样路径上稳定复现，导致 EngineCore 整个崩溃。需要修复该 kernel 的索引/边界处理，或提供修复版采样后端。

---

## 附：给沐曦的反馈清单（可直接拆成 3 个 issue）

1. **mcpy numpy 2 兼容**：请提供 mcpy 14.x（numpy2 兼容）且 `+b3.10.x` 构建后缀的 tarball；当前 mcpy 12.0.0 与镜像自带 numpy 2.2.6 不兼容，而 numpy 无法降级（ml_dtypes/tvm_ffi/xgrammar 锁死 numpy 2）。
2. **`mcIpcOpenMemHandle` 可见性限制**：CUDA_VISIBLE_DEVICES 藏卡后跨卡 IPC 打开失败（217），与 CUDA 语义不符，阻断 Mooncake PD 分离的正常 GPU 分组部署。附诊断脚本输出。
3. **`calculate_cdf_kernel` 越界**：top_p/top_k 采样路径 memory violation，引擎进程崩溃。附 vLLM 实例日志中的 kernel 名与 trap 信息。
