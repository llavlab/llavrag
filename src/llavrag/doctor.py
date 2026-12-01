"""`llavrag doctor`: is this machine ready for llavRAG, and if not, exactly what to fix.

Checks Python, OS and chip, the backend (MLX on Apple Silicon, CUDA on NVIDIA, otherwise the CPU), GPU or unified
memory and where the two models would run, free disk against the model download, whether the models are already on
disk, and whether huggingface.co answers. Ends with a verdict and an estimate of the search time per question taken
from the verified hardware in the README ("Hardware and speed"), with the hardware named. Read-only: it writes nothing
and loads no model. `--json` prints the same as one JSON object."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, backend, config, weights

GB = 1e9
GIB = 2 ** 30   # memory is shown in binary GB, as sold (a 128 GB Mac, a 12 GB card); disk and downloads in decimal GB
HEADROOM_GB = 1.0          # indexes and caches next to the models ("about 17 GB of free disk" in the README)
SPEED_PROBE_S = 3.0        # length of the optional download-speed sample
SPEED_PROBE_BYTES = 64 << 20
NAMES = {"judge": "llav 4B (judge)", "embedder": "Qwen3-Embedding-4B (embedder)"}

# Verified hardware, from the README section "Hardware and speed" (search time per question, one question at a time).
M5_MAX = "Apple M5 Max, 128 GB unified memory"
RTX_3060 = "NVIDIA RTX 3060 12 GB"
M5_MAX_BASIS = ("measured on an Apple M5 Max (128 GB): median 12.9 s on an 11,656-passage corpus with the reference "
                "implementation of the same core; 2.6-3.4 s on the 9-passage sample folder")
RTX_3060_BASIS = ("measured on an NVIDIA RTX 3060 12 GB with the embedder swapped: median 64.9 s on an 11,656-passage "
                  "corpus")

def _check(name: str, status: str, detail: str, fix: str = "") -> dict:
    return {"name": name, "status": status, "detail": detail, "fix": fix}


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def chip_name() -> str:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def ram_total_gb() -> float:
    if sys.platform == "darwin":
        try:
            return int(_run(["sysctl", "-n", "hw.memsize"])) / GB
        except ValueError:
            return 0.0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return 0.0


def os_label() -> str:
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0] or '?'} {platform.machine()}"
    if sys.platform.startswith("linux"):
        name = "Linux"
        try:
            for line in open("/etc/os-release"):
                if line.startswith("PRETTY_NAME="):
                    name = line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        wsl = " (WSL2)" if "microsoft" in platform.release().lower() else ""
        return f"{name}{wsl} {platform.machine()}"
    return f"{platform.system()} {platform.release()} {platform.machine()}"


# ------------------------------------------------------------------------------------------------- models and disk


def model_status(kind: str) -> dict:
    """Where the weights of `kind` are and how much is still to download (no hashing: fast)."""
    m = weights.manifest(kind)
    total = sum(f.get("size", 0) for f in m["files"])
    env = os.environ.get(f"LLAVRAG_{weights.KINDS[kind]}_PATH")
    if env:
        path = Path(env).expanduser()
        ok = (path / "config.json").exists()
        return {"kind": kind, "name": m["name"], "path": str(path), "present": ok, "via": f"LLAVRAG_{weights.KINDS[kind]}_PATH",
                "total_bytes": total, "missing_bytes": 0 if ok else total}
    target = config.models_dir() / m["name"]
    if (target / ".complete").exists():
        return {"kind": kind, "name": m["name"], "path": str(target), "present": True, "via": "downloaded",
                "total_bytes": total, "missing_bytes": 0}
    missing = weights.missing_bytes(kind)
    return {"kind": kind, "name": m["name"], "path": str(target), "present": False,
            "via": "partial download" if missing < total else "not downloaded", "total_bytes": total,
            "missing_bytes": missing}


def hf_cache_copy(kind: str) -> str | None:
    """A copy of the embedder already in the Hugging Face cache (suggested as `llavrag download embedder --from`)."""
    if kind != "embedder":
        return None
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    snaps = Path(hub) / "models--Qwen--Qwen3-Embedding-4B" / "snapshots"
    if snaps.is_dir():
        for d in sorted(snaps.iterdir()):
            if (d / "config.json").exists() and any(d.glob("*.safetensors")):
                return str(d)
    return None


def _existing_parent(path: Path) -> Path:
    path = Path(path).expanduser()
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _short(path) -> str:
    p, h = str(path), str(Path.home())
    return "~" + p[len(h):] if p == h or p.startswith(h + os.sep) else p


# ------------------------------------------------------------------------------------------------- network


def probe_network(url: str, timeout: float = 8.0) -> dict:
    """GET the first byte of a small pinned model file: reachable?, HTTP status, seconds."""
    req = urllib.request.Request(url, headers={"User-Agent": "llavrag-local", "Range": "bytes=0-0"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read(1)
            return {"ok": True, "status": r.status, "seconds": round(time.perf_counter() - t, 2)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "seconds": round(time.perf_counter() - t, 2), "error": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": None, "seconds": round(time.perf_counter() - t, 2),
                "error": str(getattr(e, "reason", e))[:200]}


def probe_speed(url: str, seconds: float = SPEED_PROBE_S, max_bytes: int = SPEED_PROBE_BYTES) -> float | None:
    """MB/s over a short sample of a real model file (read the same way the download does; data discarded)."""
    req = urllib.request.Request(url, headers={"User-Agent": "llavrag-local", "Range": f"bytes=0-{max_bytes - 1}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            got, t = 0, None
            while block := r.read(1 << 20):
                t = t or time.perf_counter()
                got += len(block)
                if time.perf_counter() - t > seconds:
                    break
            dt = time.perf_counter() - (t or time.perf_counter())
            return round(got / dt / 1e6, 1) if dt > 0.2 and got > (4 << 20) else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------- placement + speed


def _placement(dev: str, models: dict) -> dict:
    """Where the models would run now (current free memory) and with the machine's full memory."""
    from .placement import Memory, plan_search, probe
    jp, ep = models["judge"]["path"], models["embedder"]["path"]
    mem = probe(dev)
    now = plan_search(dev, jp, ep, mem=mem)
    if mem.kind == "apple":
        try:
            import mlx.core as mx
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            limit = info.get("max_recommended_working_set_size", 0) / GB
        except Exception:  # noqa: BLE001
            limit = 0.0
        full_mem = Memory("apple", limit or mem.accel_total_gb * 0.75, mem.accel_total_gb, mem.accel_total_gb)
    else:
        full_mem = Memory(mem.kind, mem.accel_total_gb, mem.accel_total_gb, max(mem.ram_free_gb, ram_total_gb() * 0.8),
                          mem.note)
    full = plan_search(dev, jp, ep, mem=full_mem)

    def mode(plan):
        if plan.judge_bits != 16 or plan.embed_bits != 16:
            return "8bit"
        return {"swap": "swap"}.get(plan.embed_device, "resident" if plan.embed_device == dev else "embed-cpu")

    return {"memory": mem, "now": now, "full": full, "mode_now": mode(now), "mode_full": mode(full)}


def estimate(dev: str, chip: str, mode: str, gpu: str = "", total_gb: float = 0.0) -> dict:
    """Search time per question for this machine, from the verified rows of the README table ("Hardware and speed").
    Returns text (the estimate), basis (where the number comes from, hardware named) and verified (this hardware class
    was measured)."""
    if dev in ("cpu", "mlx-cpu", "mps"):
        return {"verified": False, "hardware": None, "text": "CPU backend: tiny tests only, not practical for real folders",
                "basis": f"llavRAG is verified on an {M5_MAX} and an {RTX_3060}"}
    if dev == "mlx" and mode == "resident":
        if "M5 Max" in chip and total_gb >= 100:
            return {"verified": True, "hardware": M5_MAX, "basis": M5_MAX_BASIS,
                    "text": "about 13 s per question on a corpus of ~10k passages, about 3 s on a small folder"}
        return {"verified": False, "hardware": M5_MAX, "basis": M5_MAX_BASIS,
                "text": f"not measured on {chip}; expect more than the verified M5 Max (about 13 s per question on "
                        f"~10k passages, about 3 s on a small folder) on a chip with fewer GPU cores"}
    if dev == "mlx":
        return {"verified": False, "hardware": RTX_3060, "basis": RTX_3060_BASIS,
                "text": f"not measured on {chip} with {total_gb:.0f} GB: the two models do not both fit, so the "
                        f"embedder is reloaded for every question, as on the verified RTX 3060 (about 65 s per question)"}
    if mode == "swap" and "3060" in gpu:
        return {"verified": True, "hardware": RTX_3060, "basis": RTX_3060_BASIS,
                "text": "about 65 s per question on a corpus of ~10k passages"}
    if mode == "resident":
        return {"verified": False, "hardware": RTX_3060, "basis": RTX_3060_BASIS,
                "text": f"not measured on {gpu or 'this GPU'}; both models fit on it, so expect less than the verified "
                        f"RTX 3060, which has to swap the embedder (about 65 s per question)"}
    return {"verified": False, "hardware": RTX_3060, "basis": RTX_3060_BASIS,
            "text": f"not measured on {gpu or 'this GPU'}; with the embedder swapped, as here, the verified RTX 3060 "
                    f"took about 65 s per question"}


# ------------------------------------------------------------------------------------------------- the report


def collect(device: str | None = None, network: bool = True, speed: bool = True) -> dict:
    checks = []
    v = sys.version_info
    py_ok = (3, 11) <= v[:2] < (3, 14)
    checks.append(_check("python", "ok" if py_ok else "fail", f"Python {platform.python_version()}",
                         "" if py_ok else "llavRAG needs Python 3.11-3.13: uv tool install --python 3.12 llavrag"))
    chip, ram = chip_name(), ram_total_gb()
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    plat_ok = apple or sys.platform.startswith("linux")
    checks.append(_check("system", "ok" if plat_ok else "warn", f"{os_label()}, {chip}",
                         "" if plat_ok else "verified on macOS (Apple Silicon) and Linux (incl. WSL2); this OS is not"))

    try:
        dev = backend.resolve(device or config.device())
        desc = backend.describe(dev)
    except SystemExit as e:
        dev, desc = "none", str(e)
    except Exception as e:  # noqa: BLE001 - a broken torch / mlx install
        dev, desc = "none", f"{type(e).__name__}: {e}"
    gpu, total_gb = "", ram
    if dev == "mlx":
        checks.append(_check("backend", "ok", f"MLX on the Apple GPU ({desc.replace(' (gpu)', '')})"))
    elif dev == "cuda":
        gpu = desc.split(" cuda ", 1)[-1]
        checks.append(_check("backend", "ok", f"CUDA on {gpu} ({desc.split(' cuda ')[0]})"))
    else:
        nvidia = bool(shutil.which("nvidia-smi")) and bool(_run(["nvidia-smi", "-L"]))
        if nvidia:
            fix = ("an NVIDIA GPU is present but PyTorch cannot use it: check `nvidia-smi` and that PyTorch is a CUDA "
                   "build (python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())')")
        elif sys.platform == "darwin":
            fix = "this Mac has no Apple Silicon GPU (MLX needs an M-series chip); use an Apple Silicon Mac or an NVIDIA GPU"
        else:
            fix = "no GPU found: llavRAG needs an Apple Silicon Mac (MLX) or an NVIDIA GPU (CUDA) for real use"
        checks.append(_check("backend", "fail", f"{dev}: {desc}" if dev != "none" else desc, fix))

    models = {k: model_status(k) for k in ("judge", "embedder")}
    plan = None
    if dev in ("mlx", "cuda"):
        try:
            plan = _placement(dev, models)
            mem = plan["memory"]
            if dev == "cuda":
                total_gb = mem.accel_total_gb
            kind = "unified memory" if dev == "mlx" else "GPU memory"
            where = {"resident": "both models fit on the GPU in fp16 (full speed)",
                     "swap": "the two models do not fit together: the embedder is swapped in for each question (slower)",
                     "embed-cpu": "the judge runs on the GPU, the embedder on the CPU",
                     "8bit": "only 8-bit models fit (slower, not the exact-parity setup)"}
            detail = (f"{mem.accel_total_gb * GB / GIB:.0f} GB {kind}, {mem.accel_free_gb * GB / GIB:.0f} GB usable now; "
                      f"{where[plan['mode_now']]}")
            if plan["mode_now"] == "resident":
                checks.append(_check("memory", "ok", detail))
            elif plan["mode_full"] == "resident":
                checks.append(_check("memory", "warn", detail,
                                     "other programs hold memory now; close them for full speed (both models need "
                                     "about 17 GB of GPU or unified memory)"))
            else:
                checks.append(_check("memory", "warn", detail,
                                     "works, but slower than a machine where both models (about 17 GB) fit at once"))
        except SystemExit as e:
            checks.append(_check("memory", "fail", str(e).splitlines()[0], str(e)))
        except Exception as e:  # noqa: BLE001
            checks.append(_check("memory", "warn", f"could not read memory: {type(e).__name__}: {e}"[:200]))

    missing = sum(m["missing_bytes"] for m in models.values())
    disk_at = _existing_parent(config.models_dir())
    free = shutil.disk_usage(disk_at).free
    need = missing + HEADROOM_GB * GB
    disk_ok = free >= need
    checks.append(_check("disk", "ok" if disk_ok else "fail",
                         f"{free / GB:.0f} GB free at {_short(disk_at)}; needs {need / GB:.1f} GB"
                         + (" (models + indexes)" if missing else " (indexes)"),
                         "" if disk_ok else f"free {(need - free) / GB:.1f} GB more, or put llavRAG on a larger disk: "
                                            f"export LLAVRAG_HOME=/path/on/larger/disk"))

    parts = []
    for k, m in models.items():
        if m["present"]:
            parts.append(f"{NAMES[k]} present")
        elif m["missing_bytes"] < m["total_bytes"]:
            parts.append(f"{NAMES[k]} partly downloaded ({(m['total_bytes'] - m['missing_bytes']) / GB:.1f} of "
                         f"{m['total_bytes'] / GB:.1f} GB)")
        else:
            parts.append(f"{NAMES[k]} not downloaded ({m['total_bytes'] / GB:.1f} GB)")
    bad_env = [m for m in models.values() if m["via"].startswith("LLAVRAG_") and not m["present"]]
    if bad_env:
        checks.append(_check("models", "fail", "; ".join(parts),
                             "; ".join(f"{m['via']}={m['path']} has no config.json: fix or unset it" for m in bad_env)))
    elif missing:
        hint = f"downloaded once on first use ({missing / GB:.1f} GB; resumable): `llavrag demo` or `llavrag download`"
        copy = hf_cache_copy("embedder") if not models["embedder"]["present"] else None
        if copy:
            hint += f". The embedder is already in your Hugging Face cache: llavrag download embedder --from {copy}"
        checks.append(_check("models", "todo", "; ".join(parts), hint))
    else:
        checks.append(_check("models", "ok", "; ".join(parts)))
    jm = models["judge"]
    if jm["present"] and not (Path(jm["path"]) / "calib.json").exists():
        checks.append(_check("calibration", "warn",
                             f"no calib.json next to the judge weights in {_short(jm['path'])}: probabilities would be "
                             f"raw (no Platt mapping) and results would differ from the published configuration",
                             "llavrag download judge   (adds the pinned calib.json), or copy calib.json into that folder"))

    net, mbps = None, None
    if network:
        url = weights.manifest("judge")["url"].rstrip("/") + "/config.json"
        net = probe_network(url)
        if net["ok"]:
            if missing and speed:
                mbps = probe_speed(weights.manifest("embedder")["url"].rstrip("/") + "/model-00002-of-00002.safetensors")
            detail = f"huggingface.co reachable ({net['seconds']:.2f} s)"
            if mbps:
                detail += f"; download speed {mbps:.0f} MB/s in a {SPEED_PROBE_S:.0f} s sample"
            checks.append(_check("network", "ok", detail))
        else:
            fix = ("check the internet connection or proxy (HTTPS_PROXY), or copy the models from another machine: "
                   "llavrag download judge --from DIR and llavrag download embedder --from DIR")
            checks.append(_check("network", "fail" if missing else "warn",
                                 f"huggingface.co not reachable ({net.get('error')})"
                                 + ("" if missing else "; not needed, the models are on disk"), fix if missing else ""))
    est = None
    if dev != "none":
        mode = plan["mode_full"] if plan else ""   # what this hardware does once enough memory is free
        est = estimate(dev, chip, mode, gpu, total_gb)
        if plan and plan["mode_now"] != plan["mode_full"]:
            est["text"] += " (once enough memory is free; slower until then)"
    download = None
    if missing:
        download = {"bytes": missing, "mbps": mbps,
                    "minutes": round(missing / (mbps * 1e6) / 60, 1) if mbps else None}

    fails = [c for c in checks if c["status"] == "fail"]
    warns = [c for c in checks if c["status"] == "warn"]
    verdict = "not ready" if fails else ("ready, with notes" if warns else "ready")
    return {"llavrag": __version__, "verdict": verdict, "ready": not fails, "backend": dev, "chip": chip,
            "gpu": gpu or None, "memory_gb": round(total_gb * GB / GIB, 1), "checks": checks, "models": models,
            "estimate": est, "download": download,
            "placement": plan["now"].describe() if plan else None,
            "fixes": [c["fix"] for c in fails + warns if c["fix"]]}


def render(r: dict, out=None) -> None:
    import textwrap
    out = out or sys.stdout
    w = lambda s="": print(s, file=out)  # noqa: E731

    def para(head: str, text: str, more: str = "                 "):
        w(textwrap.fill(text, 100, initial_indent=head, subsequent_indent=more))

    w(f"llavrag doctor (llavrag {r['llavrag']})")
    w()
    for c in r["checks"]:
        para(f"  {c['status']:<5} {c['name']:<8} ", c["detail"])
        if c["fix"] and c["status"] != "ok":
            para("                 -> ", c["fix"], "                    ")
    w()
    if r["estimate"]:
        para("  speed          ", r["estimate"]["text"])
        para("                 ", f"({r['estimate']['basis']})")
    if r["download"]:
        d = r["download"]
        eta = f", about {max(1, round(d['minutes']))} min at {d['mbps']:.0f} MB/s" if d["minutes"] else ""
        para("  download       ", f"first run downloads {d['bytes'] / GB:.1f} GB once{eta}")
    w()
    if r["verdict"] == "not ready":
        w(f"verdict: NOT READY. Fix {'this' if len(r['fixes']) == 1 else 'these'} first:")
        for f in [c["fix"] for c in r["checks"] if c["status"] == "fail" and c["fix"]]:
            w(f"  - {f}")
    else:
        w(f"verdict: {r['verdict'].upper()}. Next: llavrag demo")


def main(a) -> int:
    r = collect(device=a.device, network=not a.offline)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        render(r)
    return 0 if r["ready"] else 1
