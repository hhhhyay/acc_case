#!/usr/bin/env bash
#===============================================================================
# blaslt 发版验收专用 — EvalScope 客户端
#===============================================================================
# 用途：Step 3 正式发版验收。对接 EvalScope 跑发版表格里的标准评测集。
# 前置：vLLM / SGLang 服务已启动在 $ip:$port，EvalScope 已安装
#       （pip install evalscope -i https://pypi.mirrors.ustc.edu.cn/simple/）
#
# 用法：
#   bash release_eval.sh               # 默认数据集 + enable_thinking=false
#   bash release_eval.sh true          # 开 thinking（QWen3.x 推理模型）
#   bash release_eval.sh false "humaneval,gpqa_diamond"   # 指定子集
#
# 退出码：0=所有数据集 PASS 且无 crash；非 0=有数据集 FAIL 或 evalscope 异常
#===============================================================================

set -euo pipefail

# ------- 配置区（发版验收时按需改）--------

model_path="/model/qwen3.5/Qwen3.5-35B-A3B"   # ← 改成你要验的模型
ip=127.0.0.1
port=8835
batch=64
limit=None                                     # None=全量，int=前N条，float=前N%
stream_flag=1                                  # 1=加 --stream，0=不加
seed=42                                        # eval --seed
extra_args=""                                  # 透传任意 EvalScope 参数（空格分隔）

# 数据集根目录
base_data_path="/public/opendas/DL_DATA/das_dataset/eval_datas"

# 发版验收默认数据集（覆盖 VL + ASR + 代码 + 推理）
default_enable_thinking=false
default_datasets_csv="humaneval,gpqa_diamond,real_world_qa,math_vista,wenet_speech"

# 自定义路径：数据集名→完整目录；空则模糊匹配 base_data_path
custom_paths=()

# 按数据集覆盖 batch
declare -A dataset_batches=(
    [real_world_qa]=32
    [math_vista]=32
    [wenet_speech]=16
)

# ────────────────────────────────────────────────────────────────
# EvalScope 扩展字段 —— 传法速查（详见脚本底部注释块）
#
#  generation_config 扩展（max_tokens / temperature / top_p / reasoning_effort）
#    ↓ 塞在 dataset_generation_configs 里，只写差异 JSON 片段
#
#  dataset-args 扩展（filters / subset_list / max_samples / dataset_id）
#    ↓ 塞在 dataset_configs_json 里，完整 JSON 对象
# ────────────────────────────────────────────────────────────────

# 【A】generation_config 扩展字段（默认按 thinking 模型配好，直接用）
declare -A dataset_generation_configs=(
    [humaneval]='{"max_tokens":20480,                     "reasoning_effort":"low"}'
    [gpqa_diamond]='{"max_tokens":20480,"top_p":0.95,"temperature":1.0,"reasoning_effort":"low"}'
    [real_world_qa]='{"max_tokens":65536,                     "reasoning_effort":"low"}'
    [math_vista]='{"max_tokens":65536,                     "reasoning_effort":"low"}'
    [wenet_speech]='{"max_tokens":65536}'
)

# 【B】dataset-args 扁平 key=value（简单字段）
declare -A dataset_configs=(
    [humaneval]="review_timeout=30"
)

# 【C】dataset-args JSON 片段（复杂嵌套字段，原样合并进 --dataset-args）
#  截图里的 filters / subset_list 往这里塞
#  格式：[数据集名]='{"k":"v","k2":[...]}'
declare -A dataset_configs_json=(
    [wenet_speech]='{"subset_list":["dev","test_meeting"],"filters":{"remove_until":"<asr_text>"}}'
)

# generation_config 模板；__ENABLE_THINKING__ 由 $1 / default 替换
generation_config_template='{"timeout":120000,"max_tokens":20480,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"enable_thinking":__ENABLE_THINKING__}}}'

# ------- 下面都是工具函数（一般不动）--------

die() { echo "错误: $*" >&2; exit 1; }
info() { echo "[INFO] $*" >&2; }
warn() { echo "[WARNING] $*" >&2; }

trim_space() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }
json_escape_string() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '%s' "$s"; }
require_json() {
    python3 -c 'import json,sys; json.loads(sys.argv[1])' "$2" 2>/dev/null \
        || die "${1} 不是合法 JSON: ${2}"
}

normalize_name() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | sed 's/[_-]//g'; }
find_dataset_dir() {
    local search_path="$1" dataset_name="$2" dataset_normalized dir
    dataset_normalized=$(normalize_name "$dataset_name")
    for dir in "${search_path}"/*/; do
        [[ -d "$dir" ]] || continue
        if [[ "$(normalize_name "$(basename "$dir")")" == "$dataset_normalized" ]]; then
            printf '%s' "$dir"; return 0
        fi
    done
    return 1
}

get_dataset_path() {
    local ds="$1" idx="$2" custom="${custom_paths[$idx]:-}"
    if [[ -n "$custom" ]]; then
        [[ -d "$custom" ]] || die "自定义路径不存在: ${custom}"
        printf '%s' "$custom"; return 0
    fi
    if local m; m=$(find_dataset_dir "$base_data_path" "$ds"); then
        info "数据集 '${ds}' 模糊匹配: ${m}"
        printf '%s' "$m"; return 0
    fi
    warn "数据集 '${ds}' 未找到匹配，使用默认路径: ${base_data_path}/${ds}"
    printf '%s' "${base_data_path}/${ds}"
}

merge_generation_config() {
    python3 -c '
import json, sys
def deep_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): deep_merge(a[k], v)
        else: a[k] = v
    return a
print(json.dumps(deep_merge(json.loads(sys.argv[1]), json.loads(sys.argv[2])), ensure_ascii=False, separators=(",", ":")))
' "$1" "$2"
}

get_generation_config() {
    local override="${dataset_generation_configs[$1]:-}"
    [[ -z "$override" ]] && { printf '%s' "$generation_config"; return 0; }
    merge_generation_config "$generation_config" "$override"
}

build_dataset_arg_entry() {
    local ds="$1" local_path="$2" cfg="${3:-}" cfg_json="${4:-}"
    local escaped_path escaped_ds extras=()
    escaped_path=$(json_escape_string "$local_path")
    escaped_ds=$(json_escape_string "$ds")
    if [[ -n "$cfg" ]]; then
        local inner
        inner=$(printf '%s' "$cfg" | python3 -c '
import json, sys
def _auto_cast(v):
    v = v.strip()
    if v == "": return ""
    if v.lower() in ("true","false"): return v.lower() == "true"
    try: return int(v)
    except: pass
    try: return float(v)
    except: pass
    return v
kv = {}
for pair in sys.stdin.read().split(","):
    pair = pair.strip()
    if "=" in pair:
        k, v = pair.split("=", 1)
        kv[k.strip()] = _auto_cast(v)
print(json.dumps(kv, ensure_ascii=False))' 2>/dev/null || printf '{}')
        [[ "$inner" != "{}" ]] && extras+=("$inner")
    fi
    [[ -n "$cfg_json" ]] && extras+=("$cfg_json")
    if [[ ${#extras[@]} -gt 0 ]]; then
        local joined
        joined=$(printf '%s' "${extras[*]}" | python3 -c '
import json, sys
pieces = [p for p in sys.stdin.read().strip().split("\n") if p.strip()]
# 把字典合并成一个
merged = {}
for p in pieces:
    if p.strip():
        d = json.loads(p)
        merged.update(d)
print(json.dumps(merged, ensure_ascii=False))')
        printf '"%s": {"dataset_id": "%s",%s}' "$escaped_ds" "$escaped_path" "$joined"
    else
        printf '"%s": {"dataset_id": "%s"}' "$escaped_ds" "$escaped_path"
    fi
}

# 探测服务端 max_tokens 并钳制 generation_config
probe_best_max_tokens() {
    local vllm_url="http://${ip}:${port}/v1/models"
    local sglang_url="http://${ip}:${port}/server_info"
    local json_resp="" cap=""
    for url in "$sglang_url" "$vllm_url"; do
        json_resp="$(curl -fsS --connect-timeout 5 --max-time 30 "$url" 2>/dev/null || true)"
        [[ -n "$json_resp" ]] && break
    done
    [[ -z "$json_resp" ]] && { warn "server capacity 探测失败，保留默认 max_tokens"; best_max_tokens=""; return 0; }
    cap="$(printf '%s' "$json_resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
# SGLang
if isinstance(d, dict):
    for k in ("max_total_num_tokens", "max_total_tokens", "context_length"):
        try:
            v = int(d.get(k))
            if v > 0: print(v); sys.exit(0)
        except: pass
    # internal_states
    st = d.get("internal_states")
    if isinstance(st, list):
        for s in st:
            for k in ("max_total_num_tokens", "max_total_tokens"):
                try:
                    v = int(s.get(k)); 
                    if v > 0: print(v); sys.exit(0)
                except: pass
# vLLM
models = d.get("data") if isinstance(d, dict) else None
if isinstance(models, list):
    for m in models:
        try:
            v = int(m.get("max_model_len"))
            if v > 0: print(v); sys.exit(0)
        except: pass
print("")' 2>/dev/null)"
    [[ -z "$cap" ]] && { warn "capacity 解析失败"; best_max_tokens=""; return 0; }
    best_max_tokens=$((cap * 92 / 100 / 1024 * 1024))   # 92% 钳制，1024 对齐
    info "server cap=${cap} → best_max_tokens=${best_max_tokens}"
}

# 探测模型是否支持 thinking —— 真跑一次短请求，看响应有没有 reasoning 信号
# 返回三态：yes / no / unknown
# echo 结果到 stderr 主脚本消费
probe_model_thinking() {
    local api_url="http://${ip}:${port}/v1/chat/completions"
    local body http_code body_text

    # 先拿到 served model id（优先 /v1/models）
    local served_model=""
    served_model=$(curl -fsS --connect-timeout 5 --max-time 15 "http://${ip}:${port}/v1/models" 2>/dev/null \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); m=(d.get("data") or [{}])[0]; print(m.get("id") or m.get("model") or "")' 2>/dev/null || true)

    body=$(python3 -c '
import json, sys
print(json.dumps({
    "model":    sys.argv[1],
    "messages": [{"role":"user","content":"1+1等于几？只回答数字。"}],
    "max_tokens": 2048,
    "stream":    False,
    "chat_template_kwargs": {"enable_thinking": True},
}, ensure_ascii=False))' "${served_model}")

    # 用 curl -w 分离 HTTP code
    local raw
    raw=$(curl -sS --connect-timeout 5 --max-time 60 -X POST "$api_url" \
        -H "Content-Type: application/json" -d "$body" -w "\n%{http_code}" 2>/dev/null || true)
    http_code=$(printf '%s' "$raw" | tail -n1 | tr -d '[:space:]')
    body_text=$(printf '%s' "$raw" | sed '$d')

    case "$http_code" in
        "400")
            # 有些模型直接拒 enable_thinking → 明确不支持
            local err_msg
            err_msg=$(printf '%s' "$body_text" | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("error") or {}).get("message") or str(d))' 2>/dev/null || printf '%s' "$body_text")
            warn "probe 返回 HTTP 400: ${err_msg:0:200}"; model_supports_thinking="no" ;;
        "000")
            warn "probe 无法连接 ${api_url}"; model_supports_thinking="unknown" ;;
        "200")
            # 有响应，检查 reasoning 信号
            local signals
            signals=$(printf '%s' "$body_text" | python3 -c '
import json, sys
try: d = json.load(sys.stdin)
except Exception: print("no_signal"); sys.exit(0)
msg = (d.get("choices") or [{}])[0].get("message", {})
rct = msg.get("reasoning_content")
content = msg.get("content") or ""
if rct and isinstance(rct, str) and rct.strip():
    print("reasoning_content")
elif isinstance(content, str) and "<think>" in content:
    # 只要有 <think> 开头就算支持（短 probe token 不够可能截断 </think>；
    # Distill 版本只会残留孤立 </think>，不会生成 <think> token）
    print("think_tag")
else:
    print("no_signal")
')
            case "$signals" in
                reasoning_content|think_tag) model_supports_thinking="yes" ;;
                # HTTP 200 但没检测到 thinking 信号 → 设 unknown 保留用户值
                # （短 probe max_tokens、Channel 量化模型等场景都可能误判；
                #  让显式传 --thinking true 的用户意图生效，飞书基线 GPQA 就是 enable_thinking=true）
                *) model_supports_thinking="unknown" ;;
            esac ;;
        *)
            warn "probe 意外 HTTP ${http_code}"; model_supports_thinking="unknown" ;;
    esac

    echo "[INFO] probe_model_thinking → ${model_supports_thinking} (http=${http_code})" >&2
}

clamp_max_tokens() {
    local cfg="$1" label="$2"
    [[ -z "${best_max_tokens:-}" ]] && { printf '%s' "$cfg"; return; }
    python3 -c '
import json, sys
cfg = json.loads(sys.argv[1]); best = int(sys.argv[2]); label = sys.argv[3]
cur = cfg.get("max_tokens")
if cur is None: print(json.dumps(cfg, ensure_ascii=False, separators=(",", ":"))); sys.exit(0)
if int(cur) > best:
    cfg["max_tokens"] = best
    print(f"[INFO] clamp [{label}]: {cur}→{best}", file=sys.stderr)
print(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")))
' "$cfg" "$best_max_tokens" "$label"
}

# ------- 参数解析 -------
# 支持 --flag value 形式的完整覆盖，也保留原有位置参数：
#   bash release_eval.sh                              # 全用默认值
#   bash release_eval.sh true                         # 位置参数: thinking
#   bash release_eval.sh true "humaneval,gpqa_diamond" # 位置参数: thinking + datasets
#   bash release_eval.sh \
#       --model /model/qwen3.5/Qwen3.5-35B-A3B \
#       --port 8835 \
#       --thinking true \
#       --datasets humaneval,gpqa_diamond \
#       --max-tokens '{"humaneval":20480,"gpqa_diamond":20480,"real_world_qa":65536}' \
#       --reasoning-effort '{"humaneval":"low","gpqa_diamond":"low"}'
#
# 优先级：命令行 --flag > 位置参数 > 脚本顶部默认值

enable_thinking="${default_enable_thinking}"
datasets_csv="${default_datasets_csv}"
cl_model_path=""
cl_port=""
cl_max_tokens=""
cl_reasoning_effort=""
cl_top_p=""
cl_temperature=""
cl_gen_configs=""  # ← 新增：一次传所有数据集的完整 generation_config（最高优先级）

# 1) 先把 --flag value 从 $@ 里剥离出来，剩余的就是位置参数
positional=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)              cl_model_path="$2";        shift 2 ;;
        --port)               cl_port="$2";             shift 2 ;;
        --thinking)           enable_thinking="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
        --datasets)           datasets_csv="$2";        shift 2 ;;
        --max-tokens)         cl_max_tokens="$2";       shift 2 ;;
        --reasoning-effort)   cl_reasoning_effort="$2"; shift 2 ;;
        --top-p)              cl_top_p="$2";            shift 2 ;;
        --temperature)        cl_temperature="$2";      shift 2 ;;
        --gen-configs)        cl_gen_configs="$2";      shift 2 ;;   # ← 新增
        --limit)              limit="$2";               shift 2 ;;
        --batch)              batch="$2";               shift 2 ;;
        --data-path)          base_data_path="$2";      shift 2 ;;
        --no-stream)          stream_flag=0;             shift ;;
        --stream)             stream_flag=1;             shift ;;
        --seed)               seed="$2";                 shift 2 ;;
        --extra-args)         extra_args="$2";           shift 2 ;;
        --probe-only)         probe_only=1;               shift ;;
        --help|-h)
            cat <<'HELP'
release_eval.sh — EvalScope 发版验收客户端

位置参数（向后兼容）：
  $1  enable_thinking   true | false    （默认 false）
  $2  datasets_csv     逗号分隔数据集   （默认 humaneval,gpqa_diamond,real_world_qa,math_vista,wenet_speech）

完整参数（覆盖脚本顶部默认值）：
  --model PATH            模型路径
  --port INT              服务端口
  --thinking BOOL         enable_thinking
  --datasets CSV          数据集列表

  generation_config 覆盖（按优先级，高优先级覆盖低）：
    最高优先级：
      --gen-configs JSON    一次传所有数据集的完整 generation_config（EvalScope 截图结构）
                              例: '{"humaneval":{"max_tokens":20480},
                                    "gpqa_diamond":{"max_tokens":20480,"top_p":0.95,"temperature":1.0},
                                    "math_vista":{"max_tokens":65536}}'
    次优先级（--gen-configs 没传时才合并）：
      --max-tokens JSON       按数据集覆盖 max_tokens
                                '{"humaneval":20480,"gpqa_diamond":20480}'
      --reasoning-effort JSON 按数据集覆盖 reasoning_effort
                                '{"humaneval":"low","gpqa_diamond":"low"}'
      --top-p JSON            按数据集覆盖 top_p
                                '{"gpqa_diamond":0.95}'
      --temperature JSON      按数据集覆盖 temperature
                                '{"gpqa_diamond":1.0}'

  其他：
  --limit NONE|INT|FLOAT  EvalScope --limit（None=全量，int=前N条，float=前N%）
  --batch INT             --eval-batch-size
  --data-path DIR         base_data_path
  --stream / --no-stream  开关 --stream（默认开）
  --seed INT              eval --seed（默认 42）
  --extra-args STR        透传任意 EvalScope 参数（空格分隔，原样追加）
                            例: "--eval-num-gpus 4 --use-cache true"

示例（推荐 --gen-configs，一次性传所有）：
  bash release_eval.sh --model /model/qwen3.5/Qwen3.5-35B-A3B \
      --thinking true \
      --gen-configs '{
        "humaneval":       {"max_tokens":20480,                     "reasoning_effort":"low"},
        "gpqa_diamond":    {"max_tokens":20480,"top_p":0.95,"temperature":1.0,"reasoning_effort":"low"},
        "real_world_qa":   {"max_tokens":65536,                     "reasoning_effort":"low"},
        "math_vista":      {"max_tokens":65536,                     "reasoning_effort":"low"},
        "wenet_speech":    {"max_tokens":65536}
      }'

示例（冒烟测试，每个数据集只跑 1 条样本）：
  bash release_eval.sh --limit 1

示例（冒烟测试 + 关掉 stream + 换个 seed）：
  bash release_eval.sh --limit 1 --no-stream --seed 0

示例（透传 EvalScope 原生参数）：
  bash release_eval.sh --extra-args "--eval-num-gpus 4 --use-cache true"
HELP
            exit 0 ;;
        *)
            positional+=("$1"); shift ;;
    esac
done

# 2) 位置参数兜底（兼容老用法）
[[ ${#positional[@]} -ge 1 && "${positional[0]}" =~ ^(true|TRUE|True|false|FALSE|False)$ ]] \
    && enable_thinking="$(printf '%s' "${positional[0]}" | tr '[:upper:]' '[:lower:]')"
[[ ${#positional[@]} -ge 2 && -n "${positional[1]:-}" ]] && datasets_csv="${positional[1]}"

# 3) 覆盖脚本顶部默认值
[[ -n "$cl_model_path" ]] && model_path="$cl_model_path"
[[ -n "$cl_port" ]]       && port="$cl_port"

# 4) generation_config 合并 —— 优先级: --gen-configs (最高) > 4 个分项参数 > 脚本默认值
final_json=""

if [[ -n "$cl_gen_configs" ]]; then
    # ---- 最高优先级：--gen-configs 直接全量覆盖 ----
    require_json "--gen-configs" "$cl_gen_configs"
    final_json="$cl_gen_configs"
    info "使用 --gen-configs 全量覆盖 dataset_generation_configs"
elif [[ -n "$cl_max_tokens" || -n "$cl_reasoning_effort" || -n "$cl_top_p" || -n "$cl_temperature" ]]; then
    # ---- 次优先级：4 个分项参数 ----
    # 先读脚本顶部硬编码的默认值
    local_configs_json="$(grep -A100 '^declare -A dataset_generation_configs=' "$0" \
        | sed -n '/^(\s*$)/,/^)$/p' \
        | sed -e 's/^\s*\[\([^]]*\)\]=\(.*\)/\1|\2/' \
        | grep '|' \
        | python3 -c '
import json, sys
d = {}
for line in sys.stdin:
    line = line.strip()
    if not line or "|" not in line: continue
    k, v = line.split("|", 1)
    v = v.strip()
    try: d[k] = json.loads(v)
    except: pass
print(json.dumps(d, ensure_ascii=False))')"
    final_json="$(python3 -c '
import json, sys
cur = json.loads(sys.argv[1] or "{}")
def apply(arg, key):
    if not arg: return
    for ds, v in json.loads(arg).items():
        cur.setdefault(ds, {})[key] = v
apply(sys.argv[2], "max_tokens")
apply(sys.argv[3], "reasoning_effort")
apply(sys.argv[4], "top_p")
apply(sys.argv[5], "temperature")
print(json.dumps(cur, ensure_ascii=False))
' "$local_configs_json" "${cl_max_tokens:-}" "${cl_reasoning_effort:-}" "${cl_top_p:-}" "${cl_temperature:-}")"
    info "分项参数合并进默认值"
fi

# ---- 重建 dataset_generation_configs ----
if [[ -n "$final_json" ]]; then
    require_json "merged generation_config" "$final_json"
    unset dataset_generation_configs
    declare -A dataset_generation_configs
    eval "$(python3 -c '
import json, sys
for k, v in sorted(json.loads(sys.argv[1]).items()):
    print(f"dataset_generation_configs[{k}]={json.dumps(v, ensure_ascii=False)}")
' "$final_json")"
    info "最终 dataset_generation_configs → $(python3 -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1]), ensure_ascii=False))' "$final_json")"
fi

# ------- 初始化 -------
# 先探测模型是否支持 thinking（不管用户有没有显式传 --thinking）
model_supports_thinking=""   # yes / no / unknown
probe_model_thinking

# 用户显式传了 enable_thinking=true 但模型不支持 → 强制压 false
enable_thinking_final="${enable_thinking}"
if [[ "$model_supports_thinking" == "no" && "$enable_thinking" == "true" ]]; then
    warn "模型不支持 thinking，强制 enable_thinking: true → false"
    enable_thinking_final="false"
elif [[ "$model_supports_thinking" == "yes" ]]; then
    info "模型支持 thinking ✓  (enable_thinking=${enable_thinking}, 按传入值生效)"
elif [[ "$model_supports_thinking" == "unknown" ]]; then
    warn "无法判定模型 thinking 能力，按传入值 enable_thinking=${enable_thinking} 继续（可能在不支持的模型上跑崩）"
fi

generation_config="${generation_config_template//__ENABLE_THINKING__/${enable_thinking_final}}"
require_json "generation_config" "$generation_config"
probe_best_max_tokens

if [[ "${probe_only:-0}" == "1" ]]; then
    echo "=============================================="
    echo "[probe-only] 初始化完毕，跳过 EvalScope 执行"
    echo "[probe-only] model_supports_thinking = ${model_supports_thinking}"
    echo "[probe-only] enable_thinking_final  = ${enable_thinking_final}"
    echo "[probe-only] generation_config      = ${generation_config}"
    echo "[probe-only] datasets_csv           = ${datasets_csv}"
    echo "=============================================="
    exit 0
fi

bwtype=$(hostname | sed 's/[0-9].*//' | tr -cd 'A-Za-z')
model_short="${model_path##*/}"
current_time=$(date +"%Y%m%d_%H%M%S")
logpath="./${bwtype}_release_eval/${current_time}__${port}"
mkdir -p "${logpath}"
logfile="${logpath}/eval.log"
info "logpath=${logpath}  enable_thinking=${enable_thinking_final}  datasets=${datasets_csv}  model_short=${model_short}"

# ------- 构造 dataset-args -------
declare -a datasets=()
IFS=',' read -ra datasets <<< "$datasets_csv"

dataset_arg_map=()
dataset_gen_map=()
dataset_batch_map=()
for i in "${!datasets[@]}"; do
    ds="${datasets[$i]}"
    [[ -n "$ds" ]] || continue
    local_path="$(get_dataset_path "$ds" "$i")"
    [[ -d "$local_path" ]] || warn "数据集目录不存在: ${local_path}（EvalScope 可能会自动下载）"
    cfg="${dataset_generation_configs[$ds]:-}"
    gen="$(clamp_max_tokens "$(get_generation_config "$ds")" "$ds")"
    dataset_arg_map+=("$(build_dataset_arg_entry "$ds" "$local_path" "${dataset_configs[$ds]:-}" "${dataset_configs_json[$ds]:-}")")
    dataset_gen_map+=("$gen")
    dataset_batch_map+=("${dataset_batches[$ds]:-$batch}")
    require_json "dataset_arg_map[${ds}]" "${dataset_arg_map[-1]}"
    require_json "dataset_gen_map[${ds}]" "${gen}"
done

# ---- 构建 name→idx 映射（切段后按名找 dataset_arg_map 条目）----
declare -A _ds_idx_map
for i in "${!datasets[@]}"; do
    _ds_idx_map["${datasets[$i]}"]=$i
done

# ---- 按 CSV 顺序做相邻同配置切段：硬约束保序，相邻且 (gen, batch) 相同才合并 ----
run_seg_datasets=()
run_seg_cfgs=()
run_seg_batches=()
_cur_key=""
_cur_ds_list=()

for i in "${!datasets[@]}"; do
    _cfg="${dataset_gen_map[$i]}"
    _b="${dataset_batch_map[$i]}"
    _ds_key="${_cfg}"$'\037'"${_b}"
    if [[ -n "$_cur_key" && "$_ds_key" == "$_cur_key" ]]; then
        _cur_ds_list+=("${datasets[$i]}")
        continue
    fi
    if [[ -n "$_cur_key" ]]; then
        run_seg_datasets+=("$(IFS=' '; printf '%s' "${_cur_ds_list[*]}")")
        run_seg_cfgs+=("${_cur_key%%$'\037'*}")
        run_seg_batches+=("${_cur_key#*$'\037'}")
    fi
    _cur_key="$_ds_key"
    _cur_ds_list=("${datasets[$i]}")
done
if [[ -n "$_cur_key" ]]; then
    run_seg_datasets+=("$(IFS=' '; printf '%s' "${_cur_ds_list[*]}")")
    run_seg_cfgs+=("${_cur_key%%$'\037'*}")
    run_seg_batches+=("${_cur_key#*$'\037'}")
fi
unset _cur_key _cur_ds_list _ds_key
[[ ${#run_seg_datasets[@]} -gt 0 ]] || die "评测切段结果为空"

info "datasets=[${datasets[*]}]  log=${logfile}"
info "切段 ${#run_seg_datasets[@]} 段（按 generation_config + batch 分组）"

# ---- 循环每段调 evalscope ----
for seg_i in "${!run_seg_datasets[@]}"; do
    cfg="${run_seg_cfgs[$seg_i]}"
    group_batch="${run_seg_batches[$seg_i]}"

    read -ra group_datasets <<< "${run_seg_datasets[$seg_i]}"
    [[ ${#group_datasets[@]} -gt 0 ]] || die "评测分组数据集为空"

    entries=()
    for ds in "${group_datasets[@]}"; do
        [[ -n "${_ds_idx_map[$ds]:-}" ]] || die "找不到数据集 '${ds}' 的索引"
        entries+=("${dataset_arg_map[${_ds_idx_map[$ds]}]}")
    done
    datasets_args="{$(IFS=,; printf '%s' "${entries[*]}")}"
    require_json "dataset-args (段 $((seg_i+1)))" "$datasets_args"

    info "段 $((seg_i+1))/${#run_seg_datasets[@]}: ${group_datasets[*]}  batch=${group_batch}"
    info "generation-config: ${cfg}"

    cmd_extra=()
    [[ "$limit" != "None" ]] && cmd_extra+=(--limit "$limit")
    [[ "$stream_flag" == "1" ]] && cmd_extra+=(--stream)
    [[ -n "$extra_args" ]] && cmd_extra+=($extra_args)

    set +e
    evalscope eval \
        --model "${model_path}" \
        --api-url "http://${ip}:${port}/v1" \
        --api-key EMPTY \
        --eval-type openai_api \
        --eval-batch-size "$group_batch" \
        --datasets "${group_datasets[@]}" \
        --dataset-args "${datasets_args}" \
        --generation-config "${cfg}" \
        "${cmd_extra[@]}" \
        --seed "$seed" \
        --work-dir "${logpath}" \
        2>&1 | tee -a "${logfile}"
    _pipe_exit="${PIPESTATUS[0]}"
    set -e

    [[ "${_pipe_exit}" -eq 0 ]] || die "evalscope 退出码 ${_pipe_exit} (段 $((seg_i+1))，数据集: ${group_datasets[*]})"
done

unset _ds_idx_map
info "done → ${logfile}"
