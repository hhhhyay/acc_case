#!/usr/bin/env python3
"""端到端验证：同进程起 mock 服务 + 跑 run_cases，验证完整链路。"""
import sys, threading, json, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# 1) 导入 mock 服务
import mock_vllm
from http.server import ThreadingHTTPServer
import run_cases

srv = ThreadingHTTPServer(("127.0.0.1", 18099), mock_vllm.Handler)
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()
print("[verify] mock server on 18099")

# 2) 跑所有系列
base_url = "http://127.0.0.1:18099/v1"
tmpdir = Path(tempfile.mkdtemp(prefix="verify_"))
overall_fail = 0
for series in run_cases.CASES_BY_SERIES:
    rep = run_cases.run_series(series, "mock-model", base_url, 10, "all", tmpdir / series)
    s = rep["summary"]
    overall_fail += s["fail"]
    print(f"[verify] {series:16s} total={s['total']} pass={s['pass']} fail={s['fail']} skip={s['skip']}")

srv.shutdown()
print(f"\n[verify] 总计 FAIL = {overall_fail}")
sys.exit(0 if overall_fail == 0 else 1)
