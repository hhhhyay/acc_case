#!/usr/bin/env bash
# =============================================================================
# 官方 cookbook 用例自动化验收
#   - 自动识别模型系列（identify_model.py）
#   - 跑对应系列的 curl smoke cases
#   - 判定 HTTP 状态码、content 非空、thinking 模型 reasoning_content 存在
#   - 汇总 PASS/FAIL 报告
#
# 用法:
#   # vLLM 服务
#   bash run_official_cases.sh --model /model/Qwen3.5-35B-A3B --url http://127.0.0.1:8000/v1 --backend vllm
#
#   # SGLang 服务（默认端口 30000；会跑顶层 reasoning_effort 与负向用例）
#   bash run_official_cases.sh --model /model/deepseek-v4.1 --url http://127.0.0.1:30000/v1 --backend sglang
#
#   # 只想跑某个特定系列的全部用例（跳过自动识别）
#   bash run_official_cases.sh --series qwen --url http://127.0.0.1:8000/v1
#
#   # 只跑基础用例（跳过 VL/ASR 专项端点，省时间）
#   bash run_official_cases.sh --model /model/Qwen3.5-35B-A3B --url http://127.0.0.1:8000/v1 --only basic
#
#   # 强制指定视觉能力（默认 auto 从 config.json 探测）
#   bash run_official_cases.sh --model /model/Qwen3-VL-32B --url ... --vision yes
# =============================================================================

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ---- 参数 ----
MODEL_PATH=""
BASE_URL=""
SERIES_OVERRIDE=""
ONLY="all"        # all / basic / endpoints  端点用例（rerank/embed/transcriptions）依赖服务支持
TIMEOUT=60        # 单条 case 超时秒
REPORT_DIR=""
CURL_EXTRA="-s -m ${TIMEOUT}"
BACKEND="vllm"    # vllm / sglang；sglang 会跑专有的顶层 reasoning_effort 与负向用例
VISION="auto"     # auto / yes / no；auto 时从 --model 目录的 config.json 探测视觉能力
AUDIO="auto"      # auto / yes / no；音频能力探测
MEDIA_MODE="official"  # official=官方文档示例URL / offline=内嵌base64(无外网) / dir=本地文件
MEDIA_DIR=""      # MEDIA_MODE=dir 时读取 test.png/test.mp4/test.wav

# ---- 解析 ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)   MODEL_PATH="$2";  shift 2 ;;
        --url)     BASE_URL="$2";    shift 2 ;;
        --series)  SERIES_OVERRIDE="$2"; shift 2 ;;
        --only)    ONLY="$2";        shift 2 ;;
        --timeout) TIMEOUT="$2";     shift 2 ;;
        --backend) BACKEND="$2";     shift 2 ;;
        --vision)  VISION="$2";      shift 2 ;;
        --audio)   AUDIO="$2";       shift 2 ;;
        --media-mode) MEDIA_MODE="$2"; shift 2 ;;
        --media-dir)  MEDIA_DIR="$2";  shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$BASE_URL" ]]; then
    echo "usage: $0 --url URL [--model PATH] [--series NAME] [--backend vllm|sglang]" >&2
    echo "  模型身份默认从服务 /v1/models 自动获取，--model 只需在需要读 config.json 时补充" >&2
    exit 2
fi

# ---- 依赖检查 ----
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found" >&2; exit 1; }
python3 -c "import requests" >/dev/null 2>&1 || { echo "INFO: pip install requests..."; pip install -q requests; }

# ---- 1/2. 模型身份与系列识别统一交给 run_cases.py（以服务自报为准） ----
echo "========== 目标服务 =========="
echo "Base URL : $BASE_URL"
echo "后端     : $BACKEND"
[[ -n "$MODEL_PATH" ]] && echo "模型路径 : $MODEL_PATH（仅作兜底/补充）" || echo "模型路径 : 由服务 /v1/models 自动获取"
[[ -n "$SERIES_OVERRIDE" ]] && echo "系列     : $SERIES_OVERRIDE（强制）" || echo "系列     : 由服务自报模型名自动识别"
echo "==============================="

SERIES="$SERIES_OVERRIDE"
SERVED_MODEL=""

# ---- 3. 报告目录 ----
TS="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="${SCRIPT_DIR}/reports/${TS}_${SERIES:-auto}"
mkdir -p "$REPORT_DIR"
echo "$BASE_URL" > "${REPORT_DIR}/base_url.txt"

# ---- 4. 跑用例（委托给 Python runner，处理 JSON + 判定更方便）----
python3 "${SCRIPT_DIR}/run_cases.py" \
    $([[ -n "$SERIES" ]] && echo --series "$SERIES") \
    $([[ -n "$MODEL_PATH" ]] && echo --model-path "$MODEL_PATH") \
    --base-url "$BASE_URL" \
    --timeout "$TIMEOUT" \
    --only "$ONLY" \
    --backend "$BACKEND" \
    --vision "$VISION" \
    --audio "$AUDIO" \
    --media-mode "$MEDIA_MODE" \
    $([[ -n "$MEDIA_DIR" ]] && echo --media-dir "$MEDIA_DIR") \
    --report-dir "$REPORT_DIR" \
    --curl-extra "$CURL_EXTRA" \
    --cases-dir "${SCRIPT_DIR}/cases"

RC=$?

# ---- 5. 汇总 ----
echo ""
echo "========== 执行完毕 =========="
echo "报告目录 : $REPORT_DIR"
echo "汇总文件 : ${REPORT_DIR}/summary.md"
python3 "${SCRIPT_DIR}/report.py" "${REPORT_DIR}"

exit $RC
