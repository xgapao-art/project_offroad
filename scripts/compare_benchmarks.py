#!/usr/bin/env python3
"""Compare two Project Offroad --benchmark JSON reports side by side."""

import json
import sys
from pathlib import Path


def pct_delta(base: float, new: float) -> str:
    if base <= 1e-9:
        return "   n/a "
    pct = ((new - base) / base) * 100.0
    return f"{pct:+6.1f}%"


def format_row(name: str, b: dict, n: dict) -> str:
    b_fps = float(b.get("avg_fps", 0.0))
    n_fps = float(n.get("avg_fps", 0.0))
    b_ms = float(b.get("avg_ms", 0.0))
    n_ms = float(n.get("avg_ms", 0.0))
    b_low = float(b.get("one_percent_low_fps", 0.0))
    n_low = float(n.get("one_percent_low_fps", 0.0))
    b_p99 = float(b.get("p99_ms", 0.0))
    n_p99 = float(n.get("p99_ms", 0.0))
    return (
        f"{name:<24} "
        f"{b_fps:7.1f} -> {n_fps:7.1f} ({pct_delta(b_fps, n_fps)}) | "
        f"{b_ms:6.2f} -> {n_ms:6.2f} ({pct_delta(b_ms, n_ms)}) | "
        f"{b_low:6.1f} -> {n_low:6.1f} ({pct_delta(b_low, n_low)}) | "
        f"{b_p99:6.2f} -> {n_p99:6.2f} ({pct_delta(b_p99, n_p99)})"
    )


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <base.json> <new.json>", file=sys.stderr)
        return 2

    base_path = Path(sys.argv[1])
    new_path = Path(sys.argv[2])
    base = json.loads(base_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))

    bm = base.get("metadata", {})
    nm = new.get("metadata", {})
    print("=== Project Offroad Benchmark Comparison ===")
    print(
        f"Base: {base_path}  "
        f"[{bm.get('build_type', '?')} | {bm.get('gpu_name', '?')} | "
        f"{bm.get('resolution', '?')} | {bm.get('present_mode', '?')} | {bm.get('vehicle', '?')}]"
    )
    print(
        f"New : {new_path}  "
        f"[{nm.get('build_type', '?')} | {nm.get('gpu_name', '?')} | "
        f"{nm.get('resolution', '?')} | {nm.get('present_mode', '?')} | {nm.get('vehicle', '?')}]"
    )
    print("-" * 124)
    print(
        f"{'Phase':<24} "
        f"{'Avg FPS (base -> new)':^27} | "
        f"{'Avg ms (base -> new)':^25} | "
        f"{'1% Low FPS':^25} | "
        f"{'p99 ms':^25}"
    )
    print("-" * 124)

    base_phases = {p["name"]: p for p in base.get("phases", [])}
    new_phases = {p["name"]: p for p in new.get("phases", [])}
    seen = []
    for p in base.get("phases", []):
        name = p["name"]
        seen.append(name)
        if name in new_phases:
            print(format_row(name, p, new_phases[name]))
    for p in new.get("phases", []):
        if p["name"] not in seen:
            print(f"{p['name']:<24} (only in new report)")

    print("-" * 124)
    print(format_row("OVERALL", base.get("overall", {}), new.get("overall", {})))
    print("=" * 124)

    def print_breakdown_comparison(title: str, key: str, fields: list[tuple[str, str]]) -> None:
        bo = base.get("overall", {}).get(key)
        no = new.get("overall", {}).get(key)
        if not isinstance(bo, dict) or not isinstance(no, dict):
            return
        print(f"\n=== {title} (avg ms: base -> new, delta) ===")
        header = f"{'Phase':<24}" + "".join(f" | {label:^23}" for _, label in fields)
        sep = "-" * len(header)
        print(sep)
        print(header)
        print(sep)

        def fmt_bk_row(name: str, bdict: dict, ndict: dict) -> str:
            parts = [f"{name:<24}"]
            for field, _ in fields:
                bv = float(bdict.get(field, 0.0))
                nv = float(ndict.get(field, 0.0))
                diff = nv - bv
                parts.append(f" | {bv:5.2f}->{nv:5.2f} ({diff:+5.2f}ms)")
            return "".join(parts)

        for p in base.get("phases", []):
            name = p["name"]
            np = new_phases.get(name)
            if np and isinstance(p.get(key), dict) and isinstance(np.get(key), dict):
                print(fmt_bk_row(name, p[key], np[key]))
        print(sep)
        print(fmt_bk_row("OVERALL", bo, no))
        print("=" * len(header))

    print_breakdown_comparison(
        "CPU Breakdown Comparison",
        "cpu_breakdown_ms",
        [
            ("cpu_physics", "Physics"),
            ("cpu_world_sim", "WorldSim"),
            ("cpu_uploads", "Uploads"),
            ("cpu_acquire_wait", "Acq/Wait"),
            ("cpu_record", "Record"),
            ("cpu_submit_present", "Sub/Pres"),
        ],
    )
    print_breakdown_comparison(
        "GPU Pass Breakdown Comparison",
        "gpu_breakdown_ms",
        [
            ("gpu_total", "Total"),
            ("gpu_masks_and_transfers", "Masks/Xfr"),
            ("gpu_shadow", "Shadow"),
            ("gpu_env_cubemap", "EnvCube"),
            ("gpu_main_env", "MainEnv"),
            ("gpu_ssr_copy", "SSRCopy"),
            ("gpu_vehicle_fx_ui", "Veh/FX/UI"),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
