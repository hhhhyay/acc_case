#!/usr/bin/env python3
"""端到端自检：同进程起 mock 服务 + 跑 run_cases，验证完整链路。

覆盖 vllm 和 sglang 两个后端。
"""
import sys, threading, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import mock_vllm
from http.server import ThreadingHTTPServer
import run_cases

srv = ThreadingHTTPServer(("127.0.0.1", 18099), mock_vllm.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
print("[verify] mock server on 18099")

base_url = "http://127.0.0.1:18099/v1"
tmpdir = Path(tempfile.mkdtemp(prefix="verify_"))
overall_fail = 0

# sglang 后端的负向用例带 model_match 限定，用匹配的模型名才能覆盖到
MODEL_ALIAS = {
    "qwen": "Qwen4-35B-A3B",   # 触发 Qwen4 冲突负向用例
    "hy": "Hy3-FP8",           # 触发 Hy3 拒绝 max 负向用例
}

for backend in ("vllm", "sglang"):
    print(f"\n[verify] ===== backend={backend} =====")
    for series in run_cases.CASES_BY_SERIES:
        model = MODEL_ALIAS.get(series, "mock-model") if backend == "sglang" else "mock-model"
        rep = run_cases.run_series(
            series, model, base_url, 10, "all",
            tmpdir / f"{backend}_{series}", backend=backend,
            modalities={"image": True, "video": True, "audio": True},
            media=run_cases.MEDIA_OFFLINE | {"video": "data:video/mp4;base64,AAAA"},
        )
        s = rep["summary"]
        overall_fail += s["fail"]
        print(f"[verify] {series:16s} total={s['total']:2d} pass={s['pass']:2d} fail={s['fail']} skip={s['skip']}")

srv.shutdown()
print(f"\n[verify] 总计 FAIL = {overall_fail}")
sys.exit(0 if overall_fail == 0 else 1)
