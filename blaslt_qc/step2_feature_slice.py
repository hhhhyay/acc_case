#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blaslt_qc_step2_feature_slice.py —— 发版镜像质检 Step 2（场景化探测）
====================================================================
目的：纯质检、不修。用更贴近真实 VL patch / ASR encoder / 多模态特征
拼接的 LayerNorm + Linear 路径，探测当前镜像是否会在实际模型中触发算错。

Step 1 已证明 libhipblaslt 是否带毒，但真实模型能否被触发取决于
   (a) 真实前向中是否有 BF16 的小维度激活切片送入 hipblaslt
   (b) CUDA allocator 是否让那块切片地址恰好落在 0x0040
本脚本用 LayerNorm + Linear + 多 patch 切片模拟真实 VL/ASR 前向链路。

跑法：
    python3 blaslt_qc_step2_feature_slice.py > step2_output.log
    python3 blaslt_qc_step2_feature_slice.py --json report.json
"""

import os, sys, json, time, argparse
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F

# ======= 验收 profile（对齐发版表格里的 VL/ASR BF16 模型）=======
PROFILES = [
    # (name, hidden, intermediate, patch_dim_or_ff, tag)
    ("Qwen3-VL-2B-Instruct",        2048, 5632, 1024, "VL-BF16"),
    ("Qwen3-VL-4B-Instruct",        3584, 9664, 1664, "VL-BF16"),
    ("Qwen3-VL-4B-Thinking",        3584, 9664, 1664, "VL-BF16"),
    ("Qwen3-VL-8B-Thinking",        3584, 9664, 1664, "VL-BF16"),
    ("Qwen3-VL-30B-A3B-Thinking",   4096, 11008, 1664, "VL-BF16"),
    ("Qwen3-VL-30B-A3B-Instruct",   4096, 11008, 1664, "VL-BF16"),
    ("Qwen3-VL-32B-Instruct",       4096, 11008, 1664, "VL-BF16"),
    ("Qwen3-VL-235B-A22B-Instruct", 8192, 28672, 1664, "VL-BF16"),
    ("Qwen2.5-VL-32B-Instruct",     4096, 14336, 1664, "VL-BF16"),
    ("Qwen2.5-VL-72B-Instruct",     8192, 28672, 1664, "VL-BF16"),
    ("Qwen2-VL-2B-Instruct",        2048, 5632, 1024, "VL-BF16"),
    ("Qwen3-ASR-0.6B",              768, 3072, None, "ASR-BF16"),
    ("Qwen3-ASR-1.7B",             1536, 6144, None, "ASR-BF16"),
]


def probe_ln_linear(hidden, ff, label):
    """模拟 Transformer Layer 的 LayerNorm + Linear + GELU。"""
    torch.manual_seed(42)
    ln = nn.LayerNorm(hidden, dtype=torch.bfloat16, device="cuda")
    lin = nn.Linear(hidden, ff, dtype=torch.bfloat16, device="cuda")
    pool = torch.randn(4 * 1024 * 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    fails = []
    for offset_bytes in [0, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 1024]:
        start = offset_bytes // 2
        x_view = pool[start:start + hidden].view(1, hidden)
        mod = x_view.data_ptr() % 65536
        with torch.no_grad():
            y_view  = F.gelu(lin(ln(x_view)))
            y_clone = F.gelu(lin(ln(x_view.clone())))
            torch.cuda.synchronize()
        neq = int((y_view.float() != y_clone.float()).sum().item())
        mdiff = float((y_view.float() - y_clone.float()).abs().max().item())
        passed = (neq == 0) and (mdiff == 0.0)
        in_window = 0x0040 <= mod < 0x0080
        if not passed:
            fails.append({"offset_bytes": offset_bytes, "addr_mod_65536": f"0x{mod:04X}",
                          "in_trigger_window": in_window, "num_diff": neq, "max_diff": mdiff})
        flag = "🔴" if not passed else "🟢"
        tag = "触发窗口" if in_window else "       "
        print(f"    {flag}  [{tag}]  off={offset_bytes:>4d}B mod=0x{mod:04X}  "
              f"{'算错' if not passed else '正确':>4s}  neq={neq}  max_diff={mdiff:.6f}")
    return fails


def probe_single_patch_proj(hidden, patch_dim, label):
    """模拟 VL 单 patch 特征 → projection 场景。"""
    if patch_dim is None:
        return []   # ASR profile 不跑这个
    torch.manual_seed(42)
    proj = nn.Linear(patch_dim, hidden, dtype=torch.bfloat16, device="cuda")
    pool = torch.randn(4 * 1024 * 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    fails = []
    for offset_bytes in [0, 32, 64, 96, 128, 160, 192, 224, 256]:
        start = offset_bytes // 2
        if start + patch_dim > pool.numel():
            continue
        single_patch = pool[start:start + patch_dim].view(1, patch_dim)
        mod = single_patch.data_ptr() % 65536
        with torch.no_grad():
            y_view  = proj(single_patch)
            y_clone = proj(single_patch.clone())
            torch.cuda.synchronize()
        neq = int((y_view.float() != y_clone.float()).sum().item())
        mdiff = float((y_view.float() - y_clone.float()).abs().max().item())
        passed = (neq == 0) and (mdiff == 0.0)
        in_window = 0x0040 <= mod < 0x0080
        if not passed:
            fails.append({"offset_bytes": offset_bytes, "addr_mod_65536": f"0x{mod:04X}",
                          "in_trigger_window": in_window, "num_diff": neq, "max_diff": mdiff})
        flag = "🔴" if not passed else "🟢"
        tag = "触发窗口" if in_window else "       "
        print(f"    {flag}  [{tag}]  off={offset_bytes:>4d}B mod=0x{mod:04X}  "
              f"{'算错' if not passed else '正确':>4s}  neq={neq}  max_diff={mdiff:.6f}")
    return fails


def probe_allocator_reuse(hidden, ff, label):
    """模拟 allocator buffer 回收复用场景。"""
    torch.manual_seed(42)
    lin1 = nn.Linear(hidden, ff, dtype=torch.bfloat16, device="cuda")
    lin2 = nn.Linear(ff, hidden, dtype=torch.bfloat16, device="cuda")
    window_fails = 0
    for trial in range(50):
        x = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
        mid_size = [ff, ff + 1, ff + 64, ff + 128, ff // 2][trial % 5]
        mid = F.gelu(lin1(x))[:, :mid_size]
        mod = mid.data_ptr() % 65536
        del mid
        torch.cuda.empty_cache()
        with torch.no_grad():
            y_real = lin2(F.gelu(lin1(x)))
            y_clone = lin2(F.gelu(lin1(x.clone().contiguous())))
            torch.cuda.synchronize()
        neq = int((y_real.float() != y_clone.float()).sum().item())
        if neq > 0 and 0x0040 <= mod < 0x0080:
            window_fails += 1
    return window_fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    print("=" * 72)
    print("  blaslt 发版镜像质检 Step 2 — VL patch / ASR encoder 场景探测")
    print(f"  {datetime.now()}")
    print("=" * 72)

    any_fail = False
    profile_results = []

    for name, hidden, ff, patch_dim, tag in PROFILES:
        print(f"\n{'─' * 60}")
        print(f"  ▶ {tag}  {name}  hidden={hidden}  ff={ff}  patch={patch_dim}")
        print(f"{'─' * 60}")

        ln_fails = probe_ln_linear(hidden, ff, name)
        patch_fails = probe_single_patch_proj(hidden, patch_dim, name)
        reuse_fails = probe_allocator_reuse(hidden, ff, name)

        fail_count = len(ln_fails) + len(patch_fails) + reuse_fails
        flag = "🔴 FAIL" if fail_count > 0 else "🟢 PASS"
        if fail_count > 0:
            any_fail = True
        print(f"  结论: {flag}  (ln_linear算错={len(ln_fails)}, patch_proj算错={len(patch_fails)}, "
              f"allocator_reuse触发={reuse_fails}/50)")

        profile_results.append({
            "profile": name, "category": tag,
            "hidden": hidden, "ff": ff, "patch_dim": patch_dim,
            "verdict": "FAIL" if fail_count > 0 else "PASS",
            "ln_linear_fail_count": len(ln_fails),
            "patch_proj_fail_count": len(patch_fails),
            "allocator_reuse_triggered": reuse_fails,
            "ln_linear_fails": ln_fails,
            "patch_proj_fails": patch_fails,
        })

    # ======= 总判定 =======
    print("\n" + "=" * 72)
    print("  📋 Step 2 发版验收判定")
    print("=" * 72)
    for r in profile_results:
        flag = "🔴" if r["verdict"] == "FAIL" else "🟢"
        print(f"  {flag}  {r['verdict']:>4s}  {r['profile']:30s}  "
              f"ln={r['ln_linear_fail_count']} patch={r['patch_proj_fail_count']} "
              f"reuse={r['allocator_reuse_triggered']}")

    print(f"\n  OVERALL: {'🔴 FAIL — 场景化路径已触发算错' if any_fail else '🟢 PASS — 场景化路径均安全'}")
    print("=" * 72)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({
                "qc_step": 2, "qc_stage": "feature_slice",
                "timestamp": str(datetime.now()),
                "verdict": "FAIL" if any_fail else "PASS",
                "profiles": profile_results,
            }, f, ensure_ascii=False, indent=2)
        print(f"  JSON 报告: {args.json}")

    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
