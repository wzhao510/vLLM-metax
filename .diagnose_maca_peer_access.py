#!/usr/bin/env python3
"""MACA GPU P2P / IPC 诊断工具（不依赖 torch.maca，直接用 MACA 运行时）。

用法（在任一目录运行均可）:
    python3 .diagnose_maca_peer_access.py

它会做三件事:
1. 列出 GPU 数量
2. 用 mcCanAccessPeer 打印 P2P 访问矩阵（"GPU 之间能不能直接摸对方显存"）
3. 用 mcIpcGetMemHandle / mcIpcOpenMemHandle 做真实的跨进程显存共享测试
   —— 这正是 Mooncake MacaTransport 在 prefiller -> decoder 时走的路径
"""

import ctypes
import multiprocessing as mp
import os
import sys

HANDLE_SIZE = 128  # 与 vllm_metax/distributed/device_communicators/cuda_wrapper.py 一致
c_int = ctypes.c_int
c_void_p = ctypes.c_void_p
c_size_t = ctypes.c_size_t
c_uint = ctypes.c_uint


class IpcMemHandle(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * HANDLE_SIZE)]


def find_mcruntime():
    """找到 MACA 运行时动态库。"""
    cands = []
    maca_path = os.environ.get("MACA_PATH")
    if maca_path:
        cands += [
            os.path.join(maca_path, "lib", "libmcruntime.so"),
            os.path.join(maca_path, "lib64", "libmcruntime.so"),
        ]
    cands += [
        "libmcruntime.so",  # 依赖 LD_LIBRARY_PATH，vllm 环境里通常可用
        "/opt/conda/lib/libmcruntime.so",
        "/opt/maca/lib/libmcruntime.so",
        "/usr/local/maca/lib/libmcruntime.so",
    ]
    for c in cands:
        try:
            return ctypes.CDLL(c), c
        except OSError:
            continue
    raise RuntimeError(
        "找不到 libmcruntime.so。请先 source MACA 环境脚本，或设置 MACA_PATH。"
    )


REQUIRED_SIG = {
    "mcGetDeviceCount": ([ctypes.POINTER(c_int)], c_int),
    "mcSetDevice": ([c_int], c_int),
    "mcMalloc": ([ctypes.POINTER(c_void_p), c_size_t], c_int),
    "mcFree": ([c_void_p], c_int),
    "mcMemset": ([c_void_p, c_int, c_size_t], c_int),
    "mcMemcpy": ([c_void_p, c_void_p, c_size_t, c_int], c_int),
    "mcIpcGetMemHandle": ([ctypes.POINTER(IpcMemHandle), c_void_p], c_int),
    "mcIpcOpenMemHandle": ([ctypes.POINTER(c_void_p), IpcMemHandle, c_uint], c_int),
    "mcIpcCloseMemHandle": ([c_void_p], c_int),
}

# 不同 MACA 版本导出的 P2P 查询函数名不一样，按优先级探测
OPTIONAL_PEER_SIG = {
    "mcDeviceCanAccessPeer": ([ctypes.POINTER(c_int), c_int, c_int], c_int),
    "mcCanAccessPeer": ([ctypes.POINTER(c_int), c_int, c_int], c_int),
    "mcGetErrorString": ([c_int], ctypes.c_char_p),
}


def bind(lib):
    """声明函数签名（不做的话 ctypes 会把指针当 int 截断，必然崩溃）。

    返回 lib 上实际存在的函数名集合。
    """
    available = set()
    missing = []
    for name, (argtypes, restype) in REQUIRED_SIG.items():
        try:
            fn = getattr(lib, name)
        except AttributeError:
            missing.append(name)
            continue
        fn.argtypes = argtypes
        fn.restype = restype
        available.add(name)
    if missing:
        raise RuntimeError(f"libmcruntime 缺少必需函数: {missing}")

    for name, (argtypes, restype) in OPTIONAL_PEER_SIG.items():
        try:
            fn = getattr(lib, name)
        except AttributeError:
            continue
        fn.argtypes = argtypes
        fn.restype = restype
        available.add(name)
    return available


def errstr(lib, code):
    try:
        s = lib.mcGetErrorString(code)
        return s.decode() if s else str(code)
    except Exception:
        return str(code)


# ---------------------------------------------------------------------------
# 子进程：模拟 decoder 进程打开 prefiller 进程在另一块 GPU 上分配的显存
# ---------------------------------------------------------------------------
def _child_open_ipc(handle_bytes, dst_gpu, marker, q, restrict=False):
    try:
        if restrict:
            # 复现真实场景：每个 vllm 进程只看得见自己那组卡。
            # 必须在加载运行时库之前设置，运行时只在 dlopen 时读一次。
            os.environ["CUDA_VISIBLE_DEVICES"] = str(dst_gpu)
            os.environ["MACA_VISIBLE_DEVICES"] = str(dst_gpu)

        lib, _ = find_mcruntime()
        bind(lib)

        cnt = c_int()
        lib.mcGetDeviceCount(ctypes.byref(cnt))
        local_dev = 0 if cnt.value == 1 else dst_gpu

        e = lib.mcSetDevice(local_dev)
        if e != 0:
            q.put(("error", f"mcSetDevice({local_dev}) 失败: {e} {errstr(lib, e)}"))
            return

        h = IpcMemHandle()
        ctypes.memmove(ctypes.byref(h), handle_bytes, HANDLE_SIZE)

        # Mooncake 的 MacaTransport 用的是 lazy peer 标志(1)，先测它；
        # 再用 flags=0 兜底，确认句柄本身能不能映射。
        ptr1 = c_void_p()
        e1 = lib.mcIpcOpenMemHandle(ctypes.byref(ptr1), h, 1)

        ptr0 = c_void_p()
        e0 = lib.mcIpcOpenMemHandle(ctypes.byref(ptr0), h, 0)

        if e1 != 0 and e0 != 0:
            q.put((
                "fail",
                f"可见卡数={cnt.value} flags=1 报错 {e1} ({errstr(lib, e1)}); "
                f"flags=0 报错 {e0} ({errstr(lib, e0)})",
            ))
            return

        if e1 == 0:
            used = 1
            ptr = ptr1
            if e0 == 0:
                lib.mcIpcCloseMemHandle(ptr0)
        else:
            used = 0
            ptr = ptr0

        # 读回 4 字节校验数据
        buf = (ctypes.c_char * 4)()
        em = lib.mcMemcpy(ctypes.byref(buf), ptr, 4, 4)  # kind=4: Default
        lib.mcIpcCloseMemHandle(ptr)
        if em != 0:
            q.put(("fail", f"打开成功(flags={used})但 mcMemcpy 失败: {em} {errstr(lib, em)}"))
            return

        got = bytes(buf)
        ok = got == bytes([marker]) * 4
        q.put(("ok" if ok else "baddata",
               f"可见卡数={cnt.value} 打开成功(flags={used}), 读取={got.hex()}"))
    except Exception as exc:  # noqa: BLE001
        q.put(("error", f"{type(exc).__name__}: {exc}"))


def main():
    print("=" * 72)
    print("MACA GPU P2P / IPC 诊断")
    print("=" * 72)

    lib, libpath = find_mcruntime()
    available = bind(lib)
    print(f"运行时库: {libpath}")

    n = c_int()
    if lib.mcGetDeviceCount(ctypes.byref(n)) != 0:
        print("[FATAL] mcGetDeviceCount 失败")
        return
    n = n.value
    print(f"GPU 数量: {n}")
    if n < 2:
        print("只有 1 块 GPU，无法做 P2P 测试。")
        return

    # ---------------- 1. P2P 能力矩阵 ----------------
    peer_fn_name = next(
        (k for k in ("mcDeviceCanAccessPeer", "mcCanAccessPeer") if k in available),
        None,
    )
    if peer_fn_name:
        print(f"\n[1] P2P 能力矩阵 ({peer_fn_name})  —— 行能否直接访问列的显存")
        print("    1 = 能，0 = 不能")
        print("      " + "".join(f"  GPU{j}" for j in range(n)))
        peer_fn = getattr(lib, peer_fn_name)
        for i in range(n):
            lib.mcSetDevice(i)
            row = []
            for j in range(n):
                can = c_int(-1)
                e = peer_fn(ctypes.byref(can), i, j)
                v = can.value if e == 0 else -1
                row.append("  -- " if i == j else f"  {v:^3d}")
            print(f"  GPU{i}" + "".join(row))
    else:
        print("\n[1] 跳过 P2P 矩阵：当前 libmcruntime 没有导出 "
              "mcDeviceCanAccessPeer / mcCanAccessPeer")
        print("    以第 2 步的真实 IPC 打开结果为准。")

    # ---------------- 2. 跨进程 IPC 测试 ----------------
    print("\n[2] 跨进程 IPC 显存共享测试（Mooncake 实际走的路径）")
    print("    父进程在 src GPU 分配显存并导出句柄，子进程在 dst GPU 打开它并读回")

    ctx = mp.get_context("spawn")
    results = {}
    marker = 0xAB

    for src in range(n):
        lib.mcSetDevice(src)
        ptr = c_void_p()
        e = lib.mcMalloc(ctypes.byref(ptr), 1024 * 1024)  # 1MB
        if e != 0:
            print(f"  [skip] GPU{src} mcMalloc 失败: {e} {errstr(lib, e)}")
            continue
        e = lib.mcMemset(ptr, marker, 1024 * 1024)
        if e != 0:
            print(f"  [skip] GPU{src} mcMemset 失败: {e} {errstr(lib, e)}")
            lib.mcFree(ptr)
            continue

        h = IpcMemHandle()
        e = lib.mcIpcGetMemHandle(ctypes.byref(h), ptr)
        if e != 0:
            print(f"  [skip] GPU{src} mcIpcGetMemHandle 失败: {e} {errstr(lib, e)}")
            lib.mcFree(ptr)
            continue
        handle_bytes = ctypes.string_at(ctypes.byref(h), HANDLE_SIZE)

        for dst in range(n):
            q = ctx.Queue()
            p = ctx.Process(
                target=_child_open_ipc, args=(handle_bytes, dst, marker, q)
            )
            p.start()
            p.join(60)
            if p.is_alive():
                p.terminate()
                p.join()
                status, msg = "timeout", "子进程超时（可能卡死）"
            else:
                try:
                    status, msg = q.get(timeout=5)
                except Exception:
                    status, msg = "error", f"子进程异常退出 exitcode={p.exitcode}"
            results[(src, dst)] = (status, msg)
            tag = {
                "ok": "OK  ",
                "fail": "FAIL",
                "baddata": "DATA",
                "timeout": "TIME",
                "error": "ERR ",
            }.get(status, status)
            print(f"  [{tag}] GPU{src} -> GPU{dst}: {msg}")

        lib.mcFree(ptr)

    # ---------------- 3. 限制可见卡 + lazy peer 标志 ----------------
    print("\n[3] 复现真实场景：每个进程只看得见自己那组卡")
    print("    flags=1 是 Mooncake MacaTransport 实际使用的 lazy peer 标志")
    pairs = [(0, 0), (0, 2), (1, 3), (0, 4), (1, 5), (2, 0), (4, 0)]
    pairs = [(s, d) for s, d in pairs if s < n and d < n]

    allocs = {}
    for s in sorted({s for s, _ in pairs}):
        lib.mcSetDevice(s)
        p = c_void_p()
        if lib.mcMalloc(ctypes.byref(p), 1024 * 1024) != 0:
            continue
        lib.mcMemset(p, marker, 1024 * 1024)
        h = IpcMemHandle()
        if lib.mcIpcGetMemHandle(ctypes.byref(h), p) != 0:
            lib.mcFree(p)
            continue
        allocs[s] = (p, ctypes.string_at(ctypes.byref(h), HANDLE_SIZE))

    restricted_results = {}
    for s, d in pairs:
        if s not in allocs:
            continue
        hb = allocs[s][1]
        for restrict in (False, True):
            q = ctx.Queue()
            p = ctx.Process(
                target=_child_open_ipc,
                args=(hb, d, marker, q, restrict),
            )
            p.start()
            p.join(60)
            if p.is_alive():
                p.terminate()
                p.join()
                status, msg = "timeout", "子进程超时"
            else:
                try:
                    status, msg = q.get(timeout=5)
                except Exception:
                    status, msg = "error", f"异常退出 exitcode={p.exitcode}"
            restricted_results[(s, d, restrict)] = (status, msg)
            mode = "限制可见卡" if restrict else "全部可见  "
            tag = "OK  " if status == "ok" else (
                "FAIL" if status == "fail" else status.upper()[:4]
            )
            print(f"  [{tag}] GPU{s} -> GPU{d} ({mode}): {msg}")

    for p, _ in allocs.values():
        lib.mcFree(p)

    # ---------------- 4. 结论 ----------------
    print("\n" + "=" * 72)
    print("结论与建议")
    print("=" * 72)

    same_gpu_ok = all(
        results.get((i, i), ("err", ""))[0] == "ok" for i in range(n)
    )
    cross_ok = [
        (s, d) for (s, d), (st, _) in results.items() if s != d and st == "ok"
    ]
    cross_all = [(s, d) for (s, d) in results if s != d]

    lazy_fail_unrestricted = [
        (s, d) for (s, d, r), (st, _) in restricted_results.items()
        if not r and st != "ok"
    ]
    lazy_fail_restricted = [
        (s, d) for (s, d, r), (st, _) in restricted_results.items()
        if r and st != "ok"
    ]

    if lazy_fail_unrestricted:
        print("\n[关键] 即使所有卡可见，flags=1(lazy peer) 也失败:")
        for s, d in lazy_fail_unrestricted:
            print(f"  GPU{s} -> GPU{d}")
        print("\n说明 MACA 的 IPC 不支持 lazy peer 语义，Mooncake 的 MacaTransport")
        print("恰好用了这个标志，所以必然失败。这不是 GPU 分组能解决的。")
        print("需要 MetaX 提供：1) 修复 mcIpcOpenMemHandle 的 lazy peer 支持；")
        print("或 2) 不带 lazy 标志的 Mooncake MacaTransport 版本。")
    elif lazy_fail_restricted:
        print("\n[关键] 全部可见时 flags=1 能成功，但限制 CUDA_VISIBLE_DEVICES 后失败:")
        for s, d in lazy_fail_restricted:
            print(f"  GPU{s} -> GPU{d}")
        print("\n说明 MACA 在进程只看得见部分卡时无法建立跨卡 IPC peer 映射。")
        print("修复方向：不要用 CUDA_VISIBLE_DEVICES 分组，让所有 vllm 进程都")
        print("看见全部 GPU，再用其它方式把 TP rank 绑定到指定卡（或联系 MetaX）。")
    elif cross_ok:
        print(f"\n有 {len(cross_ok)}/{len(cross_all)} 对跨 GPU IPC 成功:")
        for s, d in sorted(cross_ok):
            print(f"  GPU{s} -> GPU{d}  OK")
        print("\n可以把 prefiller / decoder 分配到这些可互通的对上。")
    else:
        print("\n所有跨 GPU IPC 都失败，只有同一块 GPU 才能共享显存。")
        print("这就是 Mooncake 报 'peer access is not supported' 的原因。")
        print("\n推荐做法：让 prefiller 和 decoder 使用同一组 GPU，例如都设为")
        print('  CUDA_VISIBLE_DEVICES="0,1"')
        print("这样二者 TP rank 落在同一块物理 GPU 上，IPC 不需要跨设备 P2P。")
        if not same_gpu_ok:
            print("\n注意：连同一块 GPU 的跨进程 IPC 都失败，说明不是拓扑问题，")
            print("可能是容器/驱动限制，请联系 MetaX 支持。")

    print("\n提示：也可以直接看硬件拓扑")
    print("  mx-smi            # 列出 GPU")
    print("  mx-smi topo -m    # 打印 P2P/互联拓扑矩阵（若该子命令存在）")


if __name__ == "__main__":
    main()
