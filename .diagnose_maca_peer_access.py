#!/usr/bin/env python3
"""诊断 MACA GPU 之间的 peer access 能力。

在你的 MACA 集群上直接运行:
    python3 diagnose_maca_peer_access.py

它会:
1. 列出所有可见 GPU
2. 检查每对 GPU 是否支持 peer access
3. 尝试跨进程 IPC memory handle 打开（模拟 Mooncake MacaTransport 的路径）
4. 输出硬件拓扑建议
"""
import multiprocessing as mp
import os
import sys
import time

def try_import_torch():
    try:
        import torch
        return torch
    except ImportError:
        print("[FATAL] 需要 PyTorch (with MACA backend) 才能运行此诊断")
        sys.exit(1)

def try_import_maca():
    """尝试直接用 MACA ctypes API"""
    import ctypes
    from ctypes import c_int, c_void_p, c_size_t, c_uint

    maca_lib_paths = [
        os.environ.get("MACA_PATH", "") + "/lib/libmcruntime.so",
        "/usr/local/maca/lib/libmcruntime.so",
        "/opt/maca/lib/libmcruntime.so",
    ]
    for path in maca_lib_paths:
        if path and os.path.exists(path):
            try:
                return ctypes.CDLL(path), path
            except OSError:
                continue
    return None, None

def check_peer_access_two_gpus(gpu_a, gpu_b, result_queue):
    """在子进程里创建两个 GPU，检查互相 peer access。"""
    import torch

    try:
        # 这个进程需要能看到 GPU a 和 b
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{gpu_a},{gpu_b}"

        # PyTorch 初始化
        torch.maca.set_device(0)  # 对应物理 gpu_a
        x_a = torch.ones(1024, device="maca:0")

        torch.maca.set_device(1)  # 对应物理 gpu_b
        x_b = torch.ones(1024, device="maca:1")

        # 尝试从 gpu_b 访问 gpu_a 的内存（zero-copy）
        torch.maca.set_device(1)
        try:
            val = x_a.to("maca:1")  # 尝试跨 GPU copy
            peer_ok = True
            peer_msg = f"maca:{gpu_a}→maca:{gpu_b} copy OK (shape={val.shape})"
        except Exception as e:
            peer_ok = False
            peer_msg = f"maca:{gpu_a}→maca:{gpu_b} FAILED: {e}"

        result_queue.put((gpu_a, gpu_b, peer_ok, peer_msg))
    except Exception as e:
        result_queue.put((gpu_a, gpu_b, False, f"exception: {e}"))

def cross_process_ipc_test(gpu_src, gpu_dst, result_queue):
    """模拟 Mooncake MacaTransport 的跨进程 IPC 路径。

    子进程 A 在 GPU gpu_src 上分配内存 → 导出 IPC handle
    子进程 B 在 GPU gpu_dst 上尝试打开这个 handle
    """
    import torch
    import ctypes
    from ctypes import Structure, c_byte, c_void_p, c_uint, c_int

    # 先找 MACA runtime
    maca_lib = None
    for path in [
        os.environ.get("MACA_PATH", "") + "/lib/libmcruntime.so",
        "/usr/local/maca/lib/libmcruntime.so",
        "/opt/maca/lib/libmcruntime.so",
    ]:
        if path and os.path.exists(path):
            try:
                maca_lib = ctypes.CDLL(path)
                break
            except OSError:
                continue

    if maca_lib is None:
        result_queue.put((gpu_src, gpu_dst, False, "找不到 libmcruntime.so"))
        return

    class IpcMemHandle(Structure):
        _fields_ = [("internal", c_byte * 128)]

    # ========== 进程 A: 在 gpu_src 上分配 + 导出 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_src)
    torch.maca.set_device(0)
    src_tensor = torch.empty(1024 * 1024, dtype=torch.float32, device="maca:0")  # 4MB
    src_tensor.fill_(42.0)
    src_ptr = src_tensor.data_ptr()

    # 导出 IPC handle
    handle = IpcMemHandle()
    maca_lib.mcIpcGetMemHandle.argtypes = [ctypes.POINTER(IpcMemHandle), c_void_p]
    maca_lib.mcIpcGetMemHandle.restype = c_int
    err = maca_lib.mcIpcGetMemHandle(ctypes.byref(handle), c_void_p(src_ptr))
    if err != 0:
        result_queue.put((gpu_src, gpu_dst, False, f"mcIpcGetMemHandle failed err={err}"))
        return

    # ========== 进程 B: 在 gpu_dst 上尝试打开 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_dst)
    torch.maca.set_device(0)  # gpu_dst 在这个进程里是 device 0

    # 尝试打开 handle —— 这就是 Mooncake MacaTransport 失败的地方
    dst_ptr = c_void_p()
    mcIpcMemLazyEnablePeerAccess = 0  # vllm_metax cuda_wrapper 里用的
    maca_lib.mcIpcOpenMemHandle.argtypes = [ctypes.POINTER(c_void_p), IpcMemHandle, c_uint]
    maca_lib.mcIpcOpenMemHandle.restype = c_int

    err = maca_lib.mcIpcOpenMemHandle(ctypes.byref(dst_ptr), handle, mcIpcMemLazyEnablePeerAccess)
    if err != 0:
        # 尝试传 1 (CUDA 标准 lazy flag)
        err2 = maca_lib.mcIpcOpenMemHandle(ctypes.byref(dst_ptr), handle, 1)
        err_str = maca_lib.mcGetErrorString(err).decode() if hasattr(maca_lib, "mcGetErrorString") else str(err)
        err_str2 = maca_lib.mcGetErrorString(err2).decode() if hasattr(maca_lib, "mcGetErrorString") else str(err2)
        result_queue.put((gpu_src, gpu_dst, False,
            f"mcIpcOpenMemHandle failed(flags=0): err={err} '{err_str}' | "
            f"flags=1: err={err2} '{err_str2}'"))
        return

    # 读一下值确认
    import ctypes as ct
    val = ct.c_float()
    maca_lib.mcMemcpy(
        ctypes.byref(val), dst_ptr, ctypes.sizeof(val),  # 读第一个 float
        4  # mcMemcpyDefault
    )
    if val.value == 42.0:
        result_queue.put((gpu_src, gpu_dst, True,
            f"IPC OK! GPU {gpu_src} → GPU {gpu_dst} handle opened, value={val.value}"))
    else:
        result_queue.put((gpu_src, gpu_dst, False,
            f"Handle opened but data mismatch: expected 42.0, got {val.value}"))

def main():
    print("=" * 70)
    print("MACA GPU Peer Access 诊断工具")
    print("=" * 70)

    torch = try_import_torch()
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"MACA available: {torch.maca.is_available()}")

    if not torch.maca.is_available():
        print("[FATAL] MACA 不可用!")
        return

    num_gpus = torch.maca.device_count()
    print(f"可见 GPU 总数: {num_gpus}")
    print(f"CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '(未设置)')}")

    # 列出所有 GPU 名
    gpus = list(range(num_gpus))
    print(f"GPU 列表: {gpus}")

    # === Test 1: 同进程 peer access ===
    print("\n" + "=" * 70)
    print("Test 1: 同进程内 GPU pair 的 peer access（torch copy）")
    print("=" * 70)

    q = mp.Queue()
    procs = []
    for a in gpus:
        for b in gpus:
            if a == b:
                continue
            p = mp.Process(target=check_peer_access_two_gpus, args=(a, b, q))
            p.start()
            procs.append(p)
    for p in procs:
        p.join()

    same_proc_results = {}
    while not q.empty():
        a, b, ok, msg = q.get()
        same_proc_results[(a, b)] = (ok, msg)
        status = "OK " if ok else "FAIL"
        print(f"  [{status}] {msg}")

    # === Test 2: 跨进程 IPC（就是 Mooncake 走的路径）===
    print("\n" + "=" * 70)
    print("Test 2: 跨进程 IPC memory handle open（模拟 Mooncake MacaTransport）")
    print("=" * 70)
    print("  这是 prefiller→decoder 场景的核心诊断\n")

    # 模拟 Mooncake disaggregated 场景：
    # src GPUs = prefiller (0,1)
    # dst GPUs = decoder (2,3,4,5)
    q2 = mp.Queue()
    procs2 = []
    for src in [0, 1]:
        for dst in [2, 3, 4, 5]:
            if dst >= num_gpus:
                continue
            p = mp.Process(target=cross_process_ipc_test, args=(src, dst, q2))
            p.start()
            procs2.append(p)
    for p in procs2:
        p.join()

    ipc_results = {}
    while not q2.empty():
        src, dst, ok, msg = q2.get()
        ipc_results[(src, dst)] = (ok, msg)
        status = "OK " if ok else "FAIL"
        print(f"  [{status}] src=GPU{src} → dst=GPU{dst}: {msg}")

    # === 汇总 ===
    print("\n" + "=" * 70)
    print("汇总 & 建议")
    print("=" * 70)

    ok_count = sum(1 for v in ipc_results.values() if v[0])
    fail_count = sum(1 for v in ipc_results.values() if not v[0])

    if ok_count == 0:
        print("\n❌ 结论: 所有跨 GPU IPC 都失败了!")
        print("\n可能原因:")
        print("  1. 你的 MACA GPU 分布在多块物理板上，板间没有 PCIe peer access")
        print("  2. MACA runtime 没有正确启用 peer access")
        print("  3. Mooncake 版本不支持当前 MACA runtime")

        print("\n建议修复:")
        print("  A) 把 prefiller 和 decoder 的 GPU 放在同一块物理板上")
        print("     比如: GPU 0,1,2,3 都在板 0，就让 prefiller 用 0,1, decoder 用 2,3")
        print("  B) 让所有进程都能看到所有 GPU (CUDA_VISIBLE_DEVICES=0,1,2,3,4,5)")
        print("     然后让 Mooncake 自己选择能 peer access 的 GPU 配对")
        print("  C) 升级 Mooncake transfer engine 到支持 host-mem fallback 的版本")
    else:
        print(f"\n✅ 有 {ok_count} 对 GPU 支持跨进程 IPC，{fail_count} 对不支持")
        print("建议把 prefiller/decoder 配对调整到支持 peer access 的 GPU 上")

    print(f"\n完整结果 (src→dst: OK/FAIL):")
    for (s, d), (ok, _) in sorted(ipc_results.items()):
        mark = "✅" if ok else "❌"
        print(f"  GPU{s} → GPU{d}: {mark}")

if __name__ == "__main__":
    main()
