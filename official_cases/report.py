#!/usr/bin/env python3
"""从 report_dir 读取 report.json + 各 raw 响应，生成 summary.md 汇总。"""
from __future__ import annotations
import json
import sys
from pathlib import Path

def main():
    report_dir = Path(sys.argv[1])
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))

    s = report["summary"]
    series = report["series"]
    model = report["served_model"]
    url = report["base_url"]
    total = s["total"]
    pass_n = s["pass"]
    fail_n = s["fail"]
    skip_n = s["skip"]

    if fail_n == 0:
        verdict = "🟢 PASS"
    else:
        verdict = "🔴 FAIL"

    lines = []
    lines.append(f"# {verdict}  官方用例验收报告")
    lines.append("")
    lines.append(f"| 项 | 值 |")
    lines.append(f"|---|---|")
    lines.append(f"| 系列 | `{series}` |")
    lines.append(f"| 模型 | `{model}` |")
    lines.append(f"| Base URL | `{url}` |")
    lines.append(f"| 执行时间 | {report['run_at']} |")
    lines.append(f"| 总用例 | {total} |")
    lines.append(f"| ✅ PASS | {pass_n} |")
    lines.append(f"| ❌ FAIL | {fail_n} |")
    lines.append(f"| ⏭️ SKIP | {skip_n} |")
    lines.append("")
    lines.append("## 逐条结果")
    lines.append("")
    lines.append("| # | 用例 | 类别 | HTTP | 延迟(ms) | 状态 | 备注 |")
    lines.append("|---|------|------|------|----------|------|------|")
    for i, r in enumerate(report["results"], 1):
        mark = {"PASS": "🟢", "FAIL": "🔴", "SKIP": "⏭️"}[r["status"]]
        cat = r.get("category", "")
        http = r.get("http", "")
        ms = r.get("latency_ms", "")
        reason = ""
        if r["status"] == "FAIL":
            reason = "; ".join(r.get("reasons", []))
        elif r["status"] == "SKIP":
            reason = r.get("reason", "")
        elif r.get("raw_file"):
            reason = f"[raw]({Path(r['raw_file']).name})"
        lines.append(f"| {i} | `{r['name']}` | {cat} | {http} | {ms} | {mark} {r['status']} | {reason} |")

    lines.append("")
    lines.append("## 执行命令")
    lines.append("```bash")
    lines.append(f"bash run_official_cases.sh --model {model} --url {url}")
    lines.append("```")

    out = "\n".join(lines)
    (report_dir / "summary.md").write_text(out, encoding="utf-8")
    print(out)

    if fail_n > 0:
        sys.exit(1)
    sys.exit(0)

if __name__ == "__main__":
    main()
