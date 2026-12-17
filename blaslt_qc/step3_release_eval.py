#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ⚠️  DEPRECATED —— 见 step3_eval_scope/ 目录下的 EvalScope bash 脚本
#                   本文件仅保留作快速 smoke（手动评测前的 sanity check）
#                   正式发版验收必须走 EvalScope：
#                     bash step3_eval_scope/blaslt_release_eval.sh
#===============================================================================
"""
blaslt_qc_step3_release_eval.py —— 发版镜像质检 Step 3（端到端发版验收 — DEPRECATED）
===========================================================================
目的：对接发版表格中定义的评测指标，对 BF16 VL/ASR 模型做端到端验收。

对接的发版评测指标（来自飞书发版表格）：
    ├── humaneval        （代码生成 —— humaneval.jsonl）
    ├── gpqa_diamond     （推理 —— gpqa_diamond.jsonl）
    ├── real_world_qa    （问答 —— real_world_qa.jsonl）
    ├── math_vista       （数学视觉 —— 带图片输入）
    ├── wenet_speech     （语音识别 WER —— 带音频输入）
    └── Retrieval        （检索 —— reranker / embedding 模型）

发版验收通过标准：
    1. 服务健康（/health 返回 200）
    2. 每个指标跑完所有样本，输出启发式质量分 ≥ 阈值
    3. 崩溃 / 挂起 / 完全无意义输出 → 对应指标 FAIL
    4. 任一指标 FAIL → 整个镜像验收 FAIL

参数：
    --base-url      vLLM openai-compatible 服务地址
    --model         模型路径（服务端注册的）
    --dataset-dir   评测数据集目录（包含 *.jsonl / *.wav / *.jpg）
    --image-dir     math_vista / VL 图片目录（可选，也可以绝对路径塞 jsonl）
    --audio-dir     ASR 音频目录（可选）
    --subset        跑哪个子集：vl / asr / humaneval / gpqa / all（默认 all）
    --timeout       单请求超时秒（默认 300）
    --json-out      输出 JSON 报告路径
    --max-samples   每个指标最多跑多少样本（默认 10，发版快速验收）

退出码：0=全部 PASS，1=有指标 FAIL，2=服务不可用/环境异常
"""

import os, sys, json, time, argparse, re, csv
from datetime import datetime
from pathlib import Path
import requests


# =================== 默认样本（dataset-dir 缺省时的 fallback）===================
DEFAULT_DATASETS = {
    # 指标: (文件名, 字段约定)
    "humaneval": {
        "file": "humaneval_sample.jsonl",
        "schema": {"prompt": "text", "stop": ["\nclass ", "\n# ", "\n\n"]},
        "description": "代码生成 HumanEval 子集 —— 每道题一段函数签名 + docstring，补全函数体",
    },
    "gpqa_diamond": {
        "file": "gpqa_diamond_sample.jsonl",
        "schema": {"question": "text", "choices": ["A", "B", "C", "D"]},
        "description": "GPQA Diamond 多选题 —— 4 选 1",
    },
    "real_world_qa": {
        "file": "real_world_qa_sample.jsonl",
        "schema": {"question": "text"},
        "description": "RealWorldQA 开放问答",
    },
    "math_vista": {
        "file": "math_vista_sample.jsonl",
        "schema": {"question": "text", "image": "path"},
        "description": "MathVista 数学视觉 —— 图片 + 文字问题",
    },
    "wenet_speech": {
        "file": "wenet_speech_sample.jsonl",
        "schema": {"audio": "path", "transcript": "text"},
        "description": "Wenet / Qwen3-ASR 语音识别 —— 音频转写",
    },
    "retrieval": {
        "file": "retrieval_sample.jsonl",
        "schema": {"query": "text", "docs": ["text"]},
        "description": "Retrieval —— reranker 打分",
    },
}

# 验收质量阈值
QUALITY_THRESHOLDS = {
    "humaneval": 0.6,      # 代码生成 ≥ 0.6（有意义函数体，非乱码）
    "gpqa_diamond": 0.7,   # 多选题 ≥ 0.7（能选中 ABCD 其一）
    "real_world_qa": 0.7,  # 问答 ≥ 0.7（有一定有效字符）
    "math_vista": 0.6,     # 数学视觉 ≥ 0.6
    "wenet_speech": 0.5,   # 语音转写 ≥ 0.5（WER ≤ 50%）
    "retrieval": 0.6,      # reranker ≥ 0.6
}


# =================== 通用工具 ===================

def post(base_url, path, payload, timeout):
    url = base_url.rstrip("/") + path
    return requests.post(url, json=payload, timeout=timeout)


def get(base_url, path, timeout):
    url = base_url.rstrip("/") + path
    return requests.get(url, timeout=timeout)


def health(base_url, timeout=10):
    try:
        r = get(base_url, "/health", timeout)
        return r.status_code == 200, r.status_code
    except Exception as e:
        return False, str(e)


def heuristic_quality(text: str, task: str):
    """
    通用启发式打分 0~1。被 hipblaslt 算错破坏的典型特征：
      - 高频重复字符/2-gram
      - 大量非自然字符
      - 输出极短
      - 对选择题完全不输出 ABCD
    """
    if not text or len(text.strip()) < 5:
        return 0.0, ["输出过短 (<5 字)"]
    reasons = []

    # 重复检测
    if re.search(r"(.)\1{4,}", text):
        reasons.append("高频重复字符")
    if re.search(r"(.{2})\1{3,}", text):
        reasons.append("高频重复 2-gram")
    if re.search(r"(.{3})\1{2,}", text):
        reasons.append("高频重复 3-gram")

    # 自然字符比例
    valid_chars = re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9\s，。、；：？！,.!?\[\]()\-/=+*]", text)
    ratio = len(valid_chars) / max(len(text), 1)
    if ratio < 0.7:
        reasons.append(f"非自然字符比例偏高 ({ratio:.0%})")

    # 任务特化
    if task == "gpqa_diamond":
        if not re.search(r"\b[A-D]\b", text.strip().upper()):
            reasons.append("未输出有效选项 A/B/C/D")
    if task == "humaneval":
        if "def " not in text and "return" not in text:
            reasons.append("未输出有效函数体")
    if task == "wenet_speech":
        if ratio < 0.6:
            reasons.append("转写文本非自然字符过多")
        if len(text) < 10:
            reasons.append("转写内容过短")

    # 加权打分
    score = 1.0
    for r in reasons:
        score -= 0.25
    if len(text) < 20:
        score -= 0.2
    if ratio < 0.7:
        score -= 0.1
    return max(0.0, min(1.0, score)), reasons or ["输出自然"]


def text_edit_distance(a: str, b: str):
    """Levenshtein 编辑距离（轻量版，够 rerank 比对用）。"""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            )
        prev = curr
    return prev[-1]


# =================== 各指标评测器 ===================

def run_chat_completion(base_url, model, prompt, image_b64=None,
                        temperature=0.0, max_tokens=512, timeout=300):
    """统一的 chat completion 调用（支持纯文本和 VL 图片）。"""
    content = [{"type": "text", "text": prompt}]
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    r = post(base_url, "/v1/chat/completions", payload, timeout)
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    try:
        data = r.json()
        return data["choices"][0]["message"]["content"], None
    except Exception as e:
        return None, f"JSON 解析失败: {e}"


def run_humaneval(base_url, model, dataset_path, max_samples, timeout):
    """HumanEval 代码生成评测。"""
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    results = []
    for idx, row in enumerate(samples):
        prompt = row.get("prompt", "")
        t0 = time.time()
        output, err = run_chat_completion(base_url, model, prompt, max_tokens=300, timeout=timeout)
        dt = time.time() - t0
        if err:
            results.append({"idx": idx, "error": err, "passed": False, "quality_score": 0.0})
            continue
        score, reasons = heuristic_quality(output, "humaneval")
        results.append({
            "idx": idx, "passed": score >= QUALITY_THRESHOLDS["humaneval"],
            "quality_score": score, "reasons": reasons, "elapsed": round(dt, 2),
            "output_preview": output[:300],
        })

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "task": "humaneval", "task_desc": "HumanEval 代码生成",
        "total": len(results), "passed": pass_count,
        "score_avg": round(sum(r["quality_score"] for r in results) / max(len(results), 1), 3),
        "verdict": "PASS" if pass_count >= len(results) * 0.8 else "FAIL",
        "samples": results,
    }


def run_gpqa_diamond(base_url, model, dataset_path, max_samples, timeout):
    """GPQA Diamond 多选题评测。"""
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    results = []
    for idx, row in enumerate(samples):
        q = row.get("question", "")
        choices = row.get("choices", [])
        prompt = f"请根据下列问题选择正确答案，只输出 A/B/C/D 中的一个字母。\n\n问题: {q}\n选项:\n"
        for i, c in enumerate(choices):
            prompt += f"  {chr(65 + i)}. {c}\n"
        t0 = time.time()
        output, err = run_chat_completion(base_url, model, prompt, max_tokens=64, timeout=timeout)
        dt = time.time() - t0
        if err:
            results.append({"idx": idx, "error": err, "passed": False, "quality_score": 0.0})
            continue
        score, reasons = heuristic_quality(output, "gpqa_diamond")
        results.append({
            "idx": idx, "passed": score >= QUALITY_THRESHOLDS["gpqa_diamond"],
            "quality_score": score, "reasons": reasons, "elapsed": round(dt, 2),
            "output_preview": output[:150],
        })

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "task": "gpqa_diamond", "task_desc": "GPQA Diamond 多选推理",
        "total": len(results), "passed": pass_count,
        "score_avg": round(sum(r["quality_score"] for r in results) / max(len(results), 1), 3),
        "verdict": "PASS" if pass_count >= len(results) * 0.8 else "FAIL",
        "samples": results,
    }


def run_real_world_qa(base_url, model, dataset_path, max_samples, timeout):
    """RealWorldQA 开放问答评测。"""
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    results = []
    for idx, row in enumerate(samples):
        q = row.get("question", "")
        t0 = time.time()
        output, err = run_chat_completion(base_url, model, q, max_tokens=256, timeout=timeout)
        dt = time.time() - t0
        if err:
            results.append({"idx": idx, "error": err, "passed": False, "quality_score": 0.0})
            continue
        score, reasons = heuristic_quality(output, "real_world_qa")
        results.append({
            "idx": idx, "passed": score >= QUALITY_THRESHOLDS["real_world_qa"],
            "quality_score": score, "reasons": reasons, "elapsed": round(dt, 2),
            "output_preview": output[:300],
        })

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "task": "real_world_qa", "task_desc": "RealWorldQA 开放问答",
        "total": len(results), "passed": pass_count,
        "score_avg": round(sum(r["quality_score"] for r in results) / max(len(results), 1), 3),
        "verdict": "PASS" if pass_count >= len(results) * 0.8 else "FAIL",
        "samples": results,
    }


def run_math_vista(base_url, model, dataset_path, max_samples, timeout, image_base_dir=None):
    """MathVista 数学视觉评测（图片 + 文字）。"""
    import base64
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    results = []
    for idx, row in enumerate(samples):
        q = row.get("question", "")
        img_rel = row.get("image", "")
        img_path = os.path.join(image_base_dir, img_rel) if image_base_dir and not os.path.isabs(img_rel) else img_rel
        img_b64 = None
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
        prompt = f"请仔细观察图片并回答问题，答案保留两位小数。问题: {q}"
        t0 = time.time()
        output, err = run_chat_completion(base_url, model, prompt, image_b64=img_b64,
                                           max_tokens=128, timeout=timeout)
        dt = time.time() - t0
        if err:
            results.append({"idx": idx, "error": err, "passed": False, "quality_score": 0.0})
            continue
        score, reasons = heuristic_quality(output, "math_vista")
        results.append({
            "idx": idx, "passed": score >= QUALITY_THRESHOLDS["math_vista"],
            "quality_score": score, "reasons": reasons, "elapsed": round(dt, 2),
            "output_preview": output[:200], "image_path": img_path if os.path.exists(img_path) else img_rel,
        })

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "task": "math_vista", "task_desc": "MathVista 数学视觉",
        "total": len(results), "passed": pass_count,
        "score_avg": round(sum(r["quality_score"] for r in results) / max(len(results), 1), 3),
        "verdict": "PASS" if pass_count >= len(results) * 0.8 else "FAIL",
        "samples": results,
    }


def run_wenet_speech(base_url, model, dataset_path, max_samples, timeout, audio_base_dir=None):
    """ASR 语音转写评测。"""
    import base64
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    results = []
    for idx, row in enumerate(samples):
        audio_rel = row.get("audio", "")
        ref_text = row.get("transcript", "")
        audio_path = os.path.join(audio_base_dir, audio_rel) if audio_base_dir and not os.path.isabs(audio_rel) else audio_rel
        if not os.path.exists(audio_path):
            results.append({"idx": idx, "error": f"音频文件不存在: {audio_path}",
                            "passed": False, "quality_score": 0.0})
            continue
        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")
        t0 = time.time()
        payload = {
            "model": model,
            "audio": {"data": audio_b64, "format": "wav"},
            "response_format": "json",
        }
        r = post(base_url, "/v1/audio/transcriptions", payload, timeout)
        dt = time.time() - t0
        if r.status_code != 200:
            results.append({"idx": idx, "error": f"HTTP {r.status_code}", "passed": False, "quality_score": 0.0})
            continue
        try:
            output = r.json().get("text", "")
        except Exception as e:
            results.append({"idx": idx, "error": f"JSON 解析失败 {e}", "passed": False, "quality_score": 0.0})
            continue

        # 启发式 WER（用编辑距离 + 长度归一化近似）
        dist = text_edit_distance(output.strip(), ref_text.strip())
        wer_approx = dist / max(len(ref_text.strip()), 1)
        score, reasons = heuristic_quality(output, "wenet_speech")
        # 组合：质量分 + WER 惩罚
        combined_score = max(0.0, score - wer_approx * 0.5)
        results.append({
            "idx": idx, "passed": combined_score >= QUALITY_THRESHOLDS["wenet_speech"],
            "quality_score": round(combined_score, 3),
            "heuristic_score": round(score, 3), "wer_approx": round(wer_approx, 3),
            "reasons": reasons, "elapsed": round(dt, 2),
            "output_preview": output[:200], "ref": ref_text[:200],
        })

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "task": "wenet_speech", "task_desc": "ASR 语音转写 WER",
        "total": len(results), "passed": pass_count,
        "score_avg": round(sum(r["quality_score"] for r in results) / max(len(results), 1), 3),
        "verdict": "PASS" if pass_count >= len(results) * 0.8 else "FAIL",
        "samples": results,
    }


# =================== 主控 ===================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="vLLM openai-compatible 服务")
    ap.add_argument("--model", required=True, help="服务端注册的模型名")
    ap.add_argument("--dataset-dir", default=None, help="评测数据目录（每个指标一个 jsonl）")
    ap.add_argument("--image-dir", default=None, help="VL/math_vista 图片目录")
    ap.add_argument("--audio-dir", default=None, help="ASR 音频目录")
    ap.add_argument("--subset", default="all", choices=["vl", "asr", "humaneval", "gpqa", "real_world_qa", "math_vista", "wenet_speech", "all"],
                    help="只跑哪些指标，默认 all")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-samples", type=int, default=10, help="每个指标最多跑的样本数")
    ap.add_argument("--json-out", default=None, help="输出 JSON 报告路径")
    args = ap.parse_args()

    print("=" * 72)
    print("  blaslt 发版镜像质检 Step 3 — 端到端发版验收")
    print(f"  {datetime.now()}  model={args.model}")
    print("=" * 72)

    # ===== 0. Health =====
    ok, status = health(args.base_url)
    print(f"\n[0] /health → {status}  {'🟢' if ok else '🔴'}")
    if not ok:
        print("  ❌ vLLM 服务不可用，退出")
        sys.exit(2)

    # ===== 1. 要跑哪些指标 =====
    subset_map = {
        "vl":  ["gpqa_diamond", "real_world_qa", "math_vista"],
        "asr": ["wenet_speech"],
        "all": ["humaneval", "gpqa_diamond", "real_world_qa", "math_vista", "wenet_speech", "retrieval"],
    }
    if args.subset in subset_map:
        tasks = subset_map[args.subset]
    else:
        tasks = [args.subset]

    # ===== 2. 定位数据集文件 =====
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else Path.cwd()
    task_run_map = {
        "humaneval":     (run_humaneval,     {"file": "humaneval.jsonl"}),
        "gpqa_diamond":  (run_gpqa_diamond,  {"file": "gpqa_diamond.jsonl"}),
        "real_world_qa": (run_real_world_qa, {"file": "real_world_qa.jsonl"}),
        "math_vista":    (run_math_vista,    {"file": "math_vista.jsonl", "image_base_dir": args.image_dir}),
        "wenet_speech":  (run_wenet_speech,  {"file": "wenet_speech.jsonl", "audio_base_dir": args.audio_dir}),
    }

    # ===== 3. 跑 =====
    task_results = []
    for task_name in tasks:
        if task_name not in task_run_map:
            print(f"  ⚠️  跳过未知指标: {task_name}")
            continue
        func, cfg = task_run_map[task_name]
        ds_path = dataset_dir / cfg["file"]
        if not ds_path.exists():
            print(f"\n[{task_name}] 数据集文件不存在 ({ds_path})，跳过")
            task_results.append({
                "task": task_name, "verdict": "SKIP",
                "reason": f"dataset file not found: {ds_path}",
            })
            continue

        print(f"\n[{task_name}] 跑评测集 {ds_path}  (最多 {args.max_samples} 题)")
        extra = {k: v for k, v in cfg.items() if k not in ("file",)}
        try:
            res = func(args.base_url, args.model, str(ds_path), args.max_samples, args.timeout, **extra)
        except Exception as e:
            res = {"task": task_name, "verdict": "FAIL", "reason": str(e), "total": 0, "passed": 0}

        flag = "🟢" if res.get("verdict") == "PASS" else "🔴"
        desc = res.get("task_desc", task_name)
        print(f"  {flag}  {desc}  verdict={res.get('verdict')}  "
              f"通过={res.get('passed', 0)}/{res.get('total', 0)}  "
              f"score_avg={res.get('score_avg', 'N/A')}")

        # 打印 FAIL 样本摘要
        for s in res.get("samples", [])[:10]:
            if not s.get("passed", True):
                err = s.get("error", "")
                reasons = ", ".join(s.get("reasons", []))
                preview = s.get("output_preview", "")
                print(f"    🔻 idx={s['idx']}  err={err or reasons or preview[:80]}")
        task_results.append(res)

    # ===== 4. 判定 =====
    print("\n" + "=" * 72)
    print("  📋 Step 3 发版验收汇总")
    print("=" * 72)
    all_pass = True
    for r in task_results:
        flag = {"PASS": "🟢", "FAIL": "🔴", "SKIP": "⚪️"}.get(r.get("verdict", "?"), "❓")
        print(f"  {flag}  {r['task']:15s}  verdict={r.get('verdict', '?'):>4s}  "
              f"{r.get('passed', r.get('total', '?')):>4s}/{r.get('total', '?')}  "
              f"score_avg={r.get('score_avg', 'N/A')}")
        if r.get("verdict") == "FAIL":
            all_pass = False

    print(f"\n  🎯 验收结论: ", end="")
    if all_pass:
        print("🟢 PASS — 当前镜像通过端到端发版数据集验收")
        exit_code = 0
    else:
        print("🔴 FAIL — 存在指标不通过，镜像不满足发版要求")
        exit_code = 1
    print("=" * 72)

    # ===== 5. JSON =====
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({
                "qc_step": 3, "qc_stage": "release_eval",
                "timestamp": str(datetime.now()),
                "base_url": args.base_url, "model": args.model,
                "verdict": "PASS" if all_pass else "FAIL",
                "exit_code": exit_code,
                "thresholds": QUALITY_THRESHOLDS,
                "task_results": task_results,
            }, f, ensure_ascii=False, indent=2)
        print(f"  JSON 报告: {args.json_out}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
