#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blaslt_qc_step1_unit.py —— 发版镜像质检 Step 1（金标准）
==========================================================
目的：只做质检、不修、不绕过。精确判定当前镜像内置 libhipblaslt.so.0.10 是否带毒。

方法：纯 PyTorch + ROCm，零 vLLM / 模型权重依赖。
    在 11 个偏移点 + 15 组 shape（覆盖 VL patch / ASR encoder / LMHead）上，
    跑 BF16 F.linear(x@offset, w, bias) vs x.clone() 结果对比。

通过标准（发版验收硬指标）：
    触发窗口 addr%65536 ∈ [0x0040,0x0080) 内的 4 个偏移点
    ─── 对所有 shape 都必须 PASS（与 clone 结果零差异）
    ─── 只要有 1 个 shape 在 1 个偏移点 FAIL，镜像判定为 🔴 不合格

用法：
    # 在任意 BW1100 / BW1000 节点上执行（Python 3.10+，已有 torch+ROCm）
    python3 blaslt_qc_step1_unit.py
    python3 blaslt_qc_step1_unit.py --json out.json     # 也存一份 JSON

退出码：0=通过，1=不通过，2=环境异常
"""

import os, sys, json, time, hashlib, argparse
from datetime import datetime
import torch, torch.nn.functional as F

# =================== 发版验收参数（不可改动）===================
# 报告中确认的触发窗口（左闭右开）
TRIGGER_WINDOW = (0x0040, 0x0080)

# 必须扫的偏移点（窗口内 4 个 + 窗口外 7 个 sanity）
OFFSETS = [0x0000, 0x0010, 0x0020, 0x0040, 0x0050, 0x0060, 0x0070,
           0x0080, 0x00C0, 0x0100, 0x0200]

# 报告确认的故障库指纹
REPORT_FAULTY_SHA = "befed8d041404c2c631bdf881c5b4e36ecb771d4d1ea7bbafa341f5592cd8226"

# 基线修复库指纹（报告给出，来自正常基线镜像）
REPORT_CLEAN_SHA = "ee6e1463"   # 报告只贴了前 8 位，作模糊匹配提示即可

# 验收 shape（覆盖报告中的典型 BF16 路径）
SHAPES = [
    # (batch, in, out, bias, label)
    (1, 5120, 152064, True,  "LMHead QwQ-32B  (报告原始复现 shape)"),
    (2, 5120, 152064, True,  "LMHead QwQ-32B  prefill bs2"),
    (1, 4096, 152064, True,  "LMHead Qwen3-VL-30B  hidden=4096"),
    (1, 3584, 152064, True,  "LMHead Qwen3-VL-4B   hidden=3584"),
    (1, 2048, 152064, True,  "LMHead Qwen3-VL-2B   hidden=2048"),
    (1, 1536, 152064, True,  "LMHead Qwen3-ASR-1.7B"),
    (1, 1024,  4096, False,  "VL patch-MLP  1x1024→4096"),
    (1,  768,  4096, False,  "VL patch-MLP  1x768→4096"),
    (1,  512,  4096, False,  "VL patch-MLP  1x512→4096"),
    (1,  256,  4096, False,  "VL patch-MLP  1x256→4096"),
    (1,  128,  4096, False,  "VL patch-MLP  1x128→4096"),
    (1,   64,  4096, False,  "VL patch-MLP  1x64→4096   (= rank32 LoRA)"),
    (1,   32,  4096, False,  "VL patch-MLP  1x32→4096"),
    (1, 1280,  4096, False,  "ASR encoder MLP  1x1280→4096"),
    (2, 1280,  4096, False,  "ASR encoder MLP  2x1280→4096"),
]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_env():
    info = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        # 尝试从 gfx 信息推断硬件型号
        try:
            info["gpu_count"] = torch.cuda.device_count()
        except Exception:
            info["gpu_count"] = 1
    # 查 libhipblaslt
    candidates = [
        "/opt/rocm/lib/libhipblaslt.so.0.10",
        "/opt/rocm/lib/libhipblaslt.so.0",
        "/opt/rocm/lib64/libhipblaslt.so.0.10",
    ]
    found = None
    for p in candidates:
        if os.path.exists(p):
            found = p; break
    info["hipblaslt_path"] = found or "NOT_FOUND"
    info["hipblaslt_sha256"] = _sha256_file(found) if found else ""
    # 镜像名（从环境变量或 hostname 推断）
    info["docker_image"] = os.environ.get("NVIDIA_VISIBLE_DEVICES", "")
    # 模糊匹配指纹
    sha = info["hipblaslt_sha256"]
    if sha == REPORT_FAULTY_SHA:
        info["fingerprint_match"] = "EXACT_FAULTY_REPORTED"
    elif sha.startswith(REPORT_CLEAN_SHA):
        info["fingerprint_match"] = "CLEAN_PREFIX_REPORTED"
    elif sha:
        info["fingerprint_match"] = "UNKNOWN"
    else:
        info["fingerprint_match"] = "NO_LIB_FOUND"
    return info


def run_one(batch, in_f, out_f, use_bias, offset_bytes, dtype=torch.bfloat16):
    torch.manual_seed(42)
    pool = torch.randn(2 * 1024 * 1024, device="cuda", dtype=dtype) * 0.2
    w = torch.randn(out_f, in_f, device="cuda", dtype=dtype) * 0.2
    b = torch.randn(out_f, device="cuda", dtype=dtype) * 0.2 if use_bias else None
    elem_bytes = 2
    start = offset_bytes // elem_bytes
    view = pool[start:start + batch * in_f].view(batch, in_f)
    clone = view.clone()
    with torch.no_grad():
        y_view  = F.linear(view,  w, b)
        y_clone = F.linear(clone, w, b)
        torch.cuda.synchronize()
    neq = int((y_view.float() != y_clone.float()).sum().item())
    total = y_view.numel()
    max_diff = float((y_view.float() - y_clone.float()).abs().max().item())
    passed = (neq == 0) and (max_diff == 0.0)
    mod = view.data_ptr() % 65536
    return neq, total, max_diff, passed, mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="额外存一份 JSON 报告")
    args = ap.parse_args()

    # ====== 0. 环境 ======
    env = probe_env()
    print("=" * 72)
    print("  blaslt 发版镜像质检 Step 1 — BF16 F.linear 偏移金标准")
    print(f"  {env['timestamp']}  torch={env['torch']}")
    print("=" * 72)
    for k, v in env.items():
        print(f"  {k:24s}: {v}")
    print()

    if not env["cuda_available"]:
        print("❌ 没 GPU 环境，退出")
        sys.exit(2)

    if env["fingerprint_match"] == "EXACT_FAULTY_REPORTED":
        print("⚠️  指纹精确命中报告故障库 (befed8d0...) —— 必然 FAIL，继续跑确认即可\n")
    elif env["fingerprint_match"] == "NO_LIB_FOUND":
        print("⚠️  找不到 libhipblaslt，可能是 CPU 环境或库路径差异\n")

    # ====== 1. 跑所有组合 ======
    rows = []
    for (b, i, o, bias, label) in SHAPES:
        for off in OFFSETS:
            neq, tot, mdiff, passed, mod = run_one(b, i, o, bias, off)
            in_window = TRIGGER_WINDOW[0] <= off < TRIGGER_WINDOW[1]
            rows.append({
                "shape": f"({b},{i},{o})", "bias": bias, "label": label,
                "offset_hex": f"0x{off:04X}", "addr_mod_65536": f"0x{mod:04X}",
                "in_trigger_window": in_window,
                "passed": passed, "num_diff": neq, "total": tot, "max_diff": mdiff,
            })

    # ====== 2. 汇总 ======
    # 发版验收只看"触发窗口内"是否全部 PASS
    window_rows = [r for r in rows if r["in_trigger_window"]]
    window_fails = [r for r in window_rows if not r["passed"]]
    window_passes = [r for r in window_rows if r["passed"]]
    sanity_fails = [r for r in rows if (not r["in_trigger_window"]) and (not r["passed"])]

    passed_all = (len(window_fails) == 0) and (len(sanity_fails) == 0)

    # 打印每个 offset 的 PASS/FAIL
    print("  各 offset / shape 结果：")
    prev_label = None
    for r in rows:
        marker = "🔴" if not r["passed"] else "🟢"
        window_flag = "【触发窗口】" if r["in_trigger_window"] else "           "
        shape_label = f"  ({r['label']})" if r["label"] != prev_label else ""
        prev_label = r["label"]
        expected_str = ""
        if r["in_trigger_window"] and r["passed"]:
            expected_str = "  ← 窗口内应算错却 PASS（库已修复）"
        elif (not r["in_trigger_window"]) and (not r["passed"]):
            expected_str = "  ← 窗口外不应算错却 FAIL（异常）"
        print(f"    {marker}  {window_flag}  off={r['offset_hex']} mod={r['addr_mod_65536']}  "
              f"{'算错→' if not r['passed'] else '正确  '} neq={r['num_diff']}/{r['total']} "
              f"max_diff={r['max_diff']:.6f}{shape_label}{expected_str}")

    # ====== 3. 验收判定 ======
    print("\n" + "=" * 72)
    print("  📋 发版验收判定")
    print("=" * 72)
    print(f"  验收标准: 触发窗口 {TRIGGER_WINDOW[0]:#06x} ~ {TRIGGER_WINDOW[1]:#06x} 内所有组合必须 PASS")
    print(f"  ────────────────────────────────────────────────────────────────")
    print(f"  触发窗口内应 PASS 总数:  {len(window_rows)}")
    print(f"    ✅ 实际 PASS:          {len(window_passes)}")
    print(f"    ❌ 实际算错(FAIL):     {len(window_fails)}")
    if window_fails:
        print(f"    明细（前 5 条）:")
        for r in window_fails[:5]:
            print(f"      • {r['label']}  off={r['offset_hex']}  neq={r['num_diff']}/{r['total']}  "
                  f"max_diff={r['max_diff']:.6f}")
        if len(window_fails) > 5:
            print(f"      ... 还有 {len(window_fails) - 5} 条")

    if sanity_fails:
        print(f"\n  ⚠️  触发窗口外也出现算错 {len(sanity_fails)} 条（非 hipblaslt 已知故障，需关注）")

    print(f"\n  验收结论: ", end="")
    if passed_all:
        print("🟢 PASS — 当前镜像 libhipblaslt BF16 路径干净，可继续后续发版流程")
        exit_code = 0
    else:
        print("🔴 FAIL — 触发窗口内存在算错，当前镜像不满足发版要求")
        exit_code = 1

    print("=" * 72)

    # ====== 4. JSON 报告 ======
    report = {
        "qc_step": 1,
        "qc_stage": "unit",
        "timestamp": env["timestamp"],
        "verdict": "PASS" if passed_all else "FAIL",
        "exit_code": exit_code,
        "env": env,
        "acceptance_standard": {
            "trigger_window": f"[{TRIGGER_WINDOW[0]:#06x}, {TRIGGER_WINDOW[1]:#06x})",
            "required": "all PASS inside window, all PASS outside",
        },
        "stats": {
            "total_combinations": len(rows),
            "window_total": len(window_rows),
            "window_pass": len(window_passes),
            "window_fail": len(window_fails),
            "sanity_fail": len(sanity_fails),
        },
        "fail_details": [
            {k: r[k] for k in ("shape", "bias", "label", "offset_hex", "addr_mod_65536",
                                "num_diff", "total", "max_diff")}
            for r in window_fails
        ],
        "all_results": rows,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"  JSON 报告已写入: {args.json}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
