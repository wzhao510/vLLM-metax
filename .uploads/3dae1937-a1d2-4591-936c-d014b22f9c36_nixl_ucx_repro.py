#!/usr/bin/env python3
"""NIXL/mixl UCX backend hang reproducer.

  python3 nixl_ucx_repro.py            # 跑对照组，打印指纹
  python3 nixl_ucx_repro.py --list     # 列出插件与参数
  python3 nixl_ucx_repro.py --backend UCX   # 单测一个后端
"""
import argparse, os, subprocess, sys, time, uuid

TIMEOUT = int(os.environ.get("REPRO_TIMEOUT", "40"))

def env_info():
    from importlib.metadata import version, PackageNotFoundError
    print("=" * 72)
    print("python", sys.version.split()[0], "| cwd", os.getcwd())
    for pkg in ("mixl", "lmcache", "vllm"):
        try:
            print(f"{pkg:8s} {version(pkg)}")
        except PackageNotFoundError:
            print(f"{pkg:8s} (no dist metadata)")
    for k in ("LD_LIBRARY_PATH", "UCX_TLS", "UCX_MODULE_EXCLUDE"):
        print(f"{k}={os.environ.get(k)}")
    print("=" * 72, flush=True)

def list_plugins():
    from nixl._api import nixl_agent, nixl_agent_config
    t0 = time.time()
    a = nixl_agent(str(uuid.uuid4()), nixl_agent_config(backends=[]))
    print(f"[PASS] agent(backends=[]) created in {time.time()-t0:.2f}s")
    print(f"[PASS] plugins = {a.plugin_list}")
    for p in a.plugin_list:
        print(f"       {p}: {a.get_plugin_params(p)}")
    print("[PASS] plugin enumeration done", flush=True)

def create_backend(name):
    from nixl._api import nixl_agent, nixl_agent_config
    t0 = time.time()
    a = nixl_agent(str(uuid.uuid4()), nixl_agent_config(backends=[]))
    print(f"[PASS] agent(backends=[]) created in {time.time()-t0:.2f}s", flush=True)
    print(f"[....] calling createBackend({name!r}) now", flush=True)
    t1 = time.time()
    a.create_backend(name)
    print(f"[PASS] createBackend({name!r}) returned in {time.time()-t1:.2f}s", flush=True)

def run_child(name):
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--backend", name],
                           capture_output=True, text=True, timeout=TIMEOUT)
        return r.returncode, (r.stdout or "") + (r.stderr or ""), False, time.time() - t0
    except subprocess.TimeoutExpired as e:
        def dec(x):
            if x is None:
                return ""
            return x.decode(errors="replace") if isinstance(x, bytes) else x
        return None, dec(e.stdout) + dec(e.stderr), True, time.time() - t0

def classify(name, rc, out, timed_out):
    marker = f"createBackend({name!r}) returned"
    if timed_out:
        return "HANG"
    if marker in out:
        return "PASS" if rc == 0 else f"PASS(exit={rc})"
    return f"FAIL(rc={rc})"

def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true")
    g.add_argument("--backend")
    args = ap.parse_args()

    if args.list:
        list_plugins()
        return 0
    if args.backend:
        create_backend(args.backend)
        return 0

    env_info()
    print(f"\n### 对照组：每个后端独立子进程创建，硬超时 {TIMEOUT}s\n")
    rows = []
    for bk in ("POSIX", "GDS", "GDS_MT", "UCX"):
        rc, out, timed_out, dt = run_child(bk)
        status = classify(bk, rc, out, timed_out)
        rows.append((bk, status, dt))
        print(f"--- {bk}: {status}  ({dt:.1f}s)")
        tail = [l for l in out.strip().splitlines() if l.strip()][-3:]
        for line in tail:
            print("      " + line)
        print()

    print("### 结果")
    for bk, status, _ in rows:
        print(f"  {bk:8s} {status}")
    print("\nFINGERPRINT: agent=OK " + " ".join(f"{b.lower()}={s}" for b, s, _ in rows))

    ucx = [s for b, s, _ in rows if b == "UCX"][0]
    others_ok = all(s.startswith("PASS") for b, s, _ in rows if b != "UCX")
    if ucx == "HANG" and others_ok:
        print("=> 复现：其余后端正常，仅 UCX 在 createBackend 挂死")
        return 1
    print("=> 未复现")
    return 0

if __name__ == "__main__":
    sys.exit(main())
