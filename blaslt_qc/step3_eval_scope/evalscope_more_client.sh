#!/usr/bin/env bash
set -euo pipefail

pip install evalscope -i https://pypi.mirrors.ustc.edu.cn/simple/ --trusted-host pypi.mirrors.ustc.edu.cn  2>/dev/null

# 用法: bash evalscope_more_client.sh [enable_thinking] [datasets]

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'

位置参数:
  $1  enable_thinking  true|false，默认见脚本配置区域
  $2  datasets         逗号分隔，默认见脚本配置区域
  $3+ 预留扩展参数（当前版本忽略）

示例:
  bash evalscope_more_client.sh true humaneval,gsm8k

环境变量（可选）:
  AUTO_MAX_TOKENS_FROM_SERVER_INFO=1  启动时探测容量并钳制 max_tokens（默认开）
    优先 SGLang /server_info（兼容 /get_server_info）；不可用则回退 vLLM /v1/models（max_model_len）
  SERVER_INFO_MAX_TOKENS_RATIO=0.92
  SERVER_INFO_MAX_TOKENS_ALIGN=1024
  （兼容旧名: AUTO_MAX_TOKENS_FROM_LOADS / LOADS_MAX_TOKENS_RATIO / LOADS_MAX_TOKENS_ALIGN）
EOF
    exit 0
fi

if ((BASH_VERSINFO[0] < 4)); then
    echo "错误: 需要 Bash 4+（当前: ${BASH_VERSION}），请用 bash4+/linux 环境运行" >&2
    exit 1
fi

# ==================== 配置区域（按需修改）====================

model_path=/model/qwen3.5/Qwen3.5-35B-A3B
ip=127.0.0.1
port=8835
# 默认 eval-batch-size；按数据集覆盖见 dataset_batches
batch=64
# 默认 limit: None/空=全部；int=前N条；float=前N%
limit=None

base_data_path="/das_dataset/eval_datas"

# 命令行未传参时的默认值
default_enable_thinking=false
default_datasets_csv="humaneval,gpqa_diamond,real_world_qa,math_vista"
# default_datasets_csv="ifbench,wenet_speech,claw_eval,competition_math,math_vista"

# 与 datasets 一一对应的自定义路径；空则走 base_data_path 匹配
custom_paths=()

# 按数据集覆盖 batch（只写差异值，正整数，语义同 batch）
declare -A dataset_batches=(
    [real_world_qa]=32
    [math_vista]=32
)

# 按数据集覆盖 limit（只写差异值，语义同 limit）
declare -A dataset_limits=(
)

# 扁平扩展配置: key=value,key2=value2
declare -A dataset_configs=(
    [humaneval]="review_timeout=30"
)

# "filters": {"remove_until": "<asr_text>"
# 嵌套 JSON，原样并入 --dataset-args
declare -A dataset_configs_json=(
    [humaneval]='{"filters":{"remove_until":"</think>"}}'
    [wenet_speech]='{"subset_list":["dev","test_meeting"],"filters":{"remove_until":"<asr_text>"}}'
)

# 默认 generation_config 模板；__ENABLE_THINKING__ 由命令行 $1 / 默认值自动替换
generation_config_template='{"timeout":120000,"max_tokens":20480,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"enable_thinking":__ENABLE_THINKING__}}}'


# 按数据集覆盖 generation_config（只写差异字段）
declare -A dataset_generation_configs=(
)

# 从服务端容量推导 max_tokens 上限；仅当配置值更大时才替换。
#   SGLang: /server_info（兼容 /get_server_info）
#           cap = min(可用: context_length, max_req_input_len, max_total_num_tokens|max_total_tokens)
#   vLLM:   /v1/models -> cap = data[0].max_model_len
#   best_max_tokens = floor(cap * ratio / align) * align
# 设 AUTO_MAX_TOKENS_FROM_SERVER_INFO=0 可关闭。
AUTO_MAX_TOKENS_FROM_SERVER_INFO="${AUTO_MAX_TOKENS_FROM_SERVER_INFO:-${AUTO_MAX_TOKENS_FROM_LOADS:-1}}"
SERVER_INFO_MAX_TOKENS_RATIO="${SERVER_INFO_MAX_TOKENS_RATIO:-${LOADS_MAX_TOKENS_RATIO:-0.92}}"
SERVER_INFO_MAX_TOKENS_ALIGN="${SERVER_INFO_MAX_TOKENS_ALIGN:-${LOADS_MAX_TOKENS_ALIGN:-1024}}"
best_max_tokens=""

# ==================== 工具函数（一般无需改动）====================

die() {
    echo "错误: $*" >&2
    exit 1
}

info() {
    echo "[INFO] $*" >&2
}

warn() {
    echo "[WARNING] $*" >&2
}

trim_space() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

json_escape_string() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    printf '%s' "$s"
}

require_json() {
    local label="$1"
    local payload="$2"
    if ! python3 -c 'import json,sys; json.loads(sys.argv[1])' "$payload" 2>/dev/null; then
        die "${label} 不是合法 JSON: ${payload}"
    fi
}

normalize_name() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | sed 's/[_-]//g'
}

find_dataset_dir() {
    local search_path="$1"
    local dataset_name="$2"
    local dataset_normalized dirname dirname_normalized dir
    dataset_normalized=$(normalize_name "$dataset_name")

    for dir in "${search_path}"/*/; do
        [[ -d "$dir" ]] || continue
        dirname=$(basename "$dir")
        dirname_normalized=$(normalize_name "$dirname")
        if [[ "$dirname_normalized" == "$dataset_normalized" ]]; then
            printf '%s' "$dir"
            return 0
        fi
    done
    return 1
}

# 优先级: custom_paths > 模糊匹配 > base_data_path/name
get_dataset_path() {
    local dataset_name="$1"
    local index="$2"
    local custom_path="${custom_paths[$index]:-}"

    if [[ -n "$custom_path" ]]; then
        if [[ -d "$custom_path" ]]; then
            info "数据集 '${dataset_name}' 使用自定义路径: ${custom_path}"
            printf '%s' "$custom_path"
            return 0
        fi
        echo "[ERROR] 自定义路径不存在: ${custom_path}" >&2
        return 1
    fi

    local matched_path
    if matched_path=$(find_dataset_dir "$base_data_path" "$dataset_name"); then
        info "数据集 '${dataset_name}' 模糊匹配成功: ${matched_path}"
        printf '%s' "$matched_path"
        return 0
    fi

    local default_path="${base_data_path}/${dataset_name}"
    warn "数据集 '${dataset_name}' 未找到匹配，使用默认路径: ${default_path}"
    printf '%s' "$default_path"
    return 0
}

merge_generation_config() {
    local base="$1"
    local override="$2"
    local merged
    if ! merged=$(python3 -c '
import json, sys

def deep_merge(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base

base = json.loads(sys.argv[1])
override = json.loads(sys.argv[2])
print(json.dumps(deep_merge(base, override), ensure_ascii=False, separators=(",", ":")))
' "$base" "$override" 2>/dev/null); then
        echo "[ERROR] generation_config 合并失败" >&2
        echo "  base: $base" >&2
        echo "  override: $override" >&2
        return 1
    fi
    printf '%s' "$merged"
}

get_generation_config() {
    local override="${dataset_generation_configs[$1]:-}"
    if [[ -z "$override" ]]; then
        printf '%s' "$generation_config"
        return 0
    fi
    merge_generation_config "$generation_config" "$override"
}

# 探测服务端容量，写入全局 best_max_tokens；失败则清空并告警。
# 优先 SGLang /get_server_info，不可用则回退 vLLM /v1/models（max_model_len）。
probe_best_max_tokens_from_server_info() {
    best_max_tokens=""
    case "${AUTO_MAX_TOKENS_FROM_SERVER_INFO}" in
        1|true|TRUE|True|yes|YES|Yes|on|ON) ;;
        *)
            info "AUTO_MAX_TOKENS_FROM_SERVER_INFO=${AUTO_MAX_TOKENS_FROM_SERVER_INFO}，跳过容量探测"
            return 0
            ;;
    esac

    if [[ ! "${SERVER_INFO_MAX_TOKENS_RATIO}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        warn "SERVER_INFO_MAX_TOKENS_RATIO 非法 (${SERVER_INFO_MAX_TOKENS_RATIO})，跳过 max_tokens 钳制"
        return 0
    fi
    # 用 awk 判断 ratio > 0，避免 bash 浮点比较
    if [[ "$(awk -v r="${SERVER_INFO_MAX_TOKENS_RATIO}" 'BEGIN {print (r > 0) ? 1 : 0}')" != "1" ]]; then
        warn "SERVER_INFO_MAX_TOKENS_RATIO 必须 > 0（当前 ${SERVER_INFO_MAX_TOKENS_RATIO}），跳过 max_tokens 钳制"
        return 0
    fi
    if [[ ! "${SERVER_INFO_MAX_TOKENS_ALIGN}" =~ ^[1-9][0-9]*$ ]]; then
        warn "SERVER_INFO_MAX_TOKENS_ALIGN 非法 (${SERVER_INFO_MAX_TOKENS_ALIGN})，跳过 max_tokens 钳制"
        return 0
    fi

    # 官方优先 /server_info；/get_server_info 为旧别名；再试 vLLM /v1/models。
    # 按「有可用容量字段」择优：SGLang 响应若无正整数字段，继续尝试 vLLM。
    local sglang_url="http://${ip}:${port}/server_info"
    local sglang_url_legacy="http://${ip}:${port}/get_server_info"
    local vllm_url="http://${ip}:${port}/v1/models"
    local sgl_json="" vllm_json="" sgl_url_used="" probe_src="" probe_url=""

    sgl_json="$(curl -fsS --connect-timeout 5 --max-time 30 "${sglang_url}" 2>/dev/null || true)"
    if [[ -n "${sgl_json}" ]]; then
        sgl_url_used="${sglang_url}"
    else
        sgl_json="$(curl -fsS --connect-timeout 5 --max-time 30 "${sglang_url_legacy}" 2>/dev/null || true)"
        [[ -n "${sgl_json}" ]] && sgl_url_used="${sglang_url_legacy}"
    fi
    vllm_json="$(curl -fsS --connect-timeout 5 --max-time 30 "${vllm_url}" 2>/dev/null || true)"

    if [[ -z "${sgl_json}" && -z "${vllm_json}" ]]; then
        warn "容量探测不可用（${sglang_url} / ${sglang_url_legacy} / ${vllm_url}），保留脚本原 max_tokens 配置"
        return 0
    fi
    if [[ -z "${sgl_json}" && -n "${vllm_json}" ]]; then
        info "/server_info 与 /get_server_info 不可用，回退 ${vllm_url}（vLLM max_model_len）"
    fi

    local probe_out="" raw_json=""
    local -a try_jsons=() try_srcs=() try_urls=()
    if [[ -n "${sgl_json}" ]]; then
        try_jsons+=("${sgl_json}")
        try_srcs+=("sglang")
        try_urls+=("${sgl_url_used}")
    fi
    if [[ -n "${vllm_json}" ]]; then
        try_jsons+=("${vllm_json}")
        try_srcs+=("vllm")
        try_urls+=("${vllm_url}")
    fi

    local _i=0 _parsed=0
    for ((_i = 0; _i < ${#try_jsons[@]}; _i++)); do
        raw_json="${try_jsons[_i]}"
        probe_src="${try_srcs[_i]}"
        probe_url="${try_urls[_i]}"
        # 只解析响应容量字段；按 JSON 形态判定 backend（不依赖本地 model_path）。
        if probe_out="$(
            printf '%s' "${raw_json}" | python3 -c '
import json, sys
ratio = float(sys.argv[1])
align = int(sys.argv[2])
hint = (sys.argv[3] if len(sys.argv) > 3 else "").strip()
d = json.load(sys.stdin)

def as_pos_int(v):
    if v is None:
        return None
    try:
        i = int(v)
    except (TypeError, ValueError):
        return None
    return i if i > 0 else None

def first_pos_int(obj, keys):
    if not isinstance(obj, dict):
        return None, None
    for k in keys:
        v = as_pos_int(obj.get(k))
        if v is not None:
            return k, v
    return None, None

def compute_best(candidates, src_name):
    cap = min(v for _, v in candidates)
    if len(candidates) == 1:
        cap_src = candidates[0][0]
    else:
        cap_src = "min(%s)" % ",".join(n for n, _ in candidates)
    best = int(cap * ratio / align) * align
    if best <= 0:
        raise SystemExit(
            "best_max_tokens<=0 (cap=%s from %s, ratio=%s, align=%s)"
            % (cap, cap_src, ratio, align)
        )
    vals = {n: v for n, v in candidates}
    print(
        "%s %s %s %s %s %s %s"
        % (
            best,
            cap,
            cap_src,
            vals.get("context_length", vals.get("max_model_len", "-")),
            vals.get("max_req_input_len", "-"),
            vals.get(
                "max_total_num_tokens",
                vals.get("max_total_tokens", "-"),
            ),
            src_name or "unknown",
        )
    )

def collect_sglang_candidates(obj):
    # 只收集值为正整数的字段；key 存在但 null 不算。
    # max_total_tokens 是旧/CLI 字段名，与 max_total_num_tokens 等价候选。
    out = []
    seen = set()
    for name, aliases in (
        ("context_length", ("context_length",)),
        ("max_req_input_len", ("max_req_input_len",)),
        ("max_total_num_tokens", ("max_total_num_tokens", "max_total_tokens")),
    ):
        key, val = first_pos_int(obj, aliases)
        if val is None or name in seen:
            continue
        out.append((name if key == name else key, val))
        seen.add(name)
    return out

# ---- SGLang /server_info（含旧 /get_server_info）----
sglang_cands = collect_sglang_candidates(d) if isinstance(d, dict) else []
# 个别版本把调度容量放在 internal_states[0]
if not sglang_cands and isinstance(d, dict):
    states = d.get("internal_states")
    if isinstance(states, list):
        for st in states:
            sglang_cands = collect_sglang_candidates(st)
            if sglang_cands:
                break

if sglang_cands:
    def _fmt(keys):
        return " ".join("%s=%s" % (k, d.get(k) if isinstance(d, dict) else None) for k in keys)

    print(
        _fmt([
            "context_length",
            "max_req_input_len",
            "max_running_requests",
            "max_total_num_tokens",
            "max_total_tokens",
        ]),
        file=sys.stderr,
    )
    print(_fmt(["tp_size", "dp_size", "status"]), file=sys.stderr)
    compute_best(sglang_cands, "sglang")
    raise SystemExit(0)

# ---- vLLM /v1/models：取第一条带 max_model_len 的 data 项 ----
models = d.get("data") if isinstance(d, dict) else None
if not isinstance(models, list) or not models:
    raise SystemExit(
        "无法识别容量响应（非 SGLang server_info / vLLM /v1/models；hint=%s）"
        % (hint or "-")
    )

picked = None
for m in models:
    if isinstance(m, dict) and as_pos_int(m.get("max_model_len")) is not None:
        picked = m
        break
if picked is None:
    raise SystemExit("/v1/models data 无可用 max_model_len")

max_model_len = as_pos_int(picked.get("max_model_len"))
print(
    "vllm id=%s max_model_len=%s"
    % (picked.get("id") or "-", max_model_len),
    file=sys.stderr,
)
compute_best([("max_model_len", max_model_len)], "vllm")
' "${SERVER_INFO_MAX_TOKENS_RATIO}" "${SERVER_INFO_MAX_TOKENS_ALIGN}" "${probe_src}"
        )"; then
            _parsed=1
            if [[ "${probe_src}" == "vllm" && -n "${sgl_json}" ]]; then
                info "SGLang server_info 无可用容量字段，改用 ${vllm_url}（max_model_len）"
            fi
            break
        fi
    done
    if [[ "${_parsed}" != "1" ]]; then
        warn "容量探测解析失败（tried=${try_srcs[*]:-?}），保留脚本原 max_tokens 配置"
        return 0
    fi

    local cap="" cap_src="" ctx_len="" max_in="" max_total="" src_tag=""
    # read 在字段不足时可能非 0；配合 set -e 需显式容忍
    read -r best_max_tokens cap cap_src ctx_len max_in max_total src_tag <<< "${probe_out}" || true
    if [[ ! "${best_max_tokens}" =~ ^[1-9][0-9]*$ ]]; then
        warn "容量探测解析结果非法 (${probe_out})，保留脚本原 max_tokens 配置"
        best_max_tokens=""
        return 0
    fi

    info "server capacity[${src_tag:-${probe_src}}]: cap=${cap} (${cap_src}) context_length/max_model_len=${ctx_len} max_req_input_len=${max_in} max_total_num_tokens=${max_total} ratio=${SERVER_INFO_MAX_TOKENS_RATIO} align=${SERVER_INFO_MAX_TOKENS_ALIGN} -> best_max_tokens=${best_max_tokens}"
}

# 仅当 generation_config.max_tokens > best_max_tokens 时严格替换为 best。
clamp_generation_config_max_tokens() {
    local label="$1"
    local cfg="$2"

    if [[ -z "${best_max_tokens}" ]]; then
        printf '%s' "$cfg"
        return 0
    fi

    local clamped=""
    if ! clamped="$(
        python3 -c '
import json, sys
cfg = json.loads(sys.argv[1])
best = int(sys.argv[2])
label = sys.argv[3]
cur = cfg.get("max_tokens")
if cur is None:
    print(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")))
    sys.exit(0)
try:
    cur_i = int(cur)
except (TypeError, ValueError):
    print(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")))
    sys.exit(0)
if cur_i > best:
    cfg["max_tokens"] = best
    print(f"[INFO] max_tokens clamp [{label}]: {cur_i} > best={best} -> {best}", file=sys.stderr)
print(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")))
' "$cfg" "$best_max_tokens" "$label"
    )"; then
        warn "数据集 '${label}' max_tokens 钳制失败，保留原 generation_config"
        printf '%s' "$cfg"
        return 0
    fi
    printf '%s' "$clamped"
}

get_dataset_limit() {
    local override="${dataset_limits[$1]:-}"
    if [[ -n "$override" ]]; then
        printf '%s' "$override"
        return 0
    fi
    printf '%s' "${limit:-None}"
}

get_dataset_batch() {
    local override="${dataset_batches[$1]:-}"
    if [[ -n "$override" ]]; then
        printf '%s' "$override"
        return 0
    fi
    printf '%s' "$batch"
}

build_limit_args() {
    local lim="$1"
    limit_args=()
    case "${lim:-}" in
        ''|None|NONE|none) ;;
        *) limit_args=(--limit "$lim") ;;
    esac
}

validate_limit_value() {
    local label="$1"
    local value="$2"
    case "${value:-}" in
        ''|None|NONE|none) ;;
        *)
            [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "${label} 非法 limit '${value}'（仅支持 None/空、整数或小数）"
            ;;
    esac
}

validate_batch_value() {
    local label="$1"
    local value="$2"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "${label} 非法 batch '${value}'（仅支持正整数）"
}

parse_config_to_json() {
    local config_str="$1"
    local json_result="{" first=true
    local pair key value formatted_value

    IFS=',' read -ra config_pairs <<< "$config_str"
    for pair in "${config_pairs[@]}"; do
        [[ -z "$pair" ]] && continue
        key=$(trim_space "${pair%%=*}")
        value=$(trim_space "${pair#*=}")
        [[ -z "$key" ]] && { echo "[ERROR] dataset_configs 存在空 key: $pair" >&2; return 1; }
        [[ "$key" =~ ^[A-Za-z0-9_]+$ ]] || {
            echo "[ERROR] dataset_configs 非法 key '${key}'（仅允许字母/数字/_）" >&2
            return 1
        }

        if [[ "$value" =~ ^(true|false)$ ]]; then
            formatted_value="$value"
        elif [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            formatted_value="$value"
        else
            formatted_value="\"$(json_escape_string "$value")\""
        fi

        if [[ "$first" == true ]]; then
            json_result="${json_result}\"${key}\": ${formatted_value}"
            first=false
        else
            json_result="${json_result}, \"${key}\": ${formatted_value}"
        fi
    done
    printf '%s' "${json_result}}"
}

strip_json_object_braces() {
    local s
    s=$(trim_space "$1")
    if [[ -z "$s" || "${s:0:1}" != "{" ]]; then
        printf '%s' "$s"
        return 0
    fi

    local i c depth=0 in_str=0 escape=0 end=-1
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        if ((escape)); then
            escape=0
            continue
        fi
        if ((in_str)); then
            if [[ "$c" == "\\" ]]; then
                escape=1
            elif [[ "$c" == '"' ]]; then
                in_str=0
            fi
            continue
        fi
        case "$c" in
            '"') in_str=1 ;;
            '{') depth=$((depth + 1)) ;;
            '}')
                depth=$((depth - 1))
                if ((depth == 0)); then
                    end=$i
                    break
                fi
                ;;
        esac
    done

    if ((end < 0)); then
        printf '%s' "$s"
        return 0
    fi
    local trailing
    trailing=$(trim_space "${s:end+1}")
    if [[ -n "$trailing" ]]; then
        printf '%s' "$s"
        return 0
    fi
    trim_space "${s:1:end-1}"
}

compact_json_fragment() {
    local s="$1"
    local result="" i c in_str=0 escape=0
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        if ((escape)); then
            result+="$c"
            escape=0
            continue
        fi
        if ((in_str)); then
            result+="$c"
            if [[ "$c" == "\\" ]]; then
                escape=1
            elif [[ "$c" == '"' ]]; then
                in_str=0
            fi
            continue
        fi
        if [[ "$c" == '"' ]]; then
            in_str=1
            result+="$c"
            continue
        fi
        [[ "$c" =~ [[:space:]] ]] && continue
        result+="$c"
    done
    printf '%s' "$result"
}

merge_json_field_fragments() {
    local merged="" sep="" part
    for part in "$@"; do
        part=$(trim_space "$part")
        [[ -z "$part" ]] && continue
        part=$(compact_json_fragment "$part")
        [[ -z "$part" ]] && continue
        merged+="${sep}${part}"
        sep=","
    done
    printf '%s' "$merged"
}

build_dataset_arg_entry() {
    local dataset="$1"
    local local_path="$2"
    local config="${3:-}"
    local config_json="${4:-}"
    local escaped_path escaped_dataset extras=()

    escaped_path=$(json_escape_string "$local_path")
    escaped_dataset=$(json_escape_string "$dataset")

    if [[ -n "$config" ]]; then
        local inner
        inner=$(strip_json_object_braces "$(parse_config_to_json "$config")")
        [[ -n "$inner" ]] && extras+=("$inner")
    fi
    if [[ -n "$config_json" ]]; then
        local inner_json
        inner_json=$(strip_json_object_braces "$config_json")
        [[ -n "$inner_json" ]] && extras+=("$inner_json")
    fi

    if [[ ${#extras[@]} -gt 0 ]]; then
        printf '"%s": {"dataset_id": "%s",%s}' \
            "$escaped_dataset" "$escaped_path" "$(merge_json_field_fragments "${extras[@]}")"
        return 0
    fi
    printf '"%s": {"dataset_id": "%s"}' "$escaped_dataset" "$escaped_path"
}

parse_datasets_csv() {
    local csv="$1"
    local raw ds
    local -A seen=()
    local -a raw_list=()

    datasets=()
    IFS=',' read -ra raw_list <<< "$csv"
    for raw in "${raw_list[@]}"; do
        ds=$(trim_space "$raw")
        [[ -z "$ds" ]] && continue
        [[ "$ds" =~ ^[A-Za-z0-9._-]+$ ]] || die "非法数据集名 '${ds}'（仅允许字母/数字/._-）"
        [[ -z "${seen[$ds]:-}" ]] || die "数据集重复: ${ds}"
        seen["$ds"]=1
        datasets+=("$ds")
    done
    [[ ${#datasets[@]} -gt 0 ]] || die "datasets 解析结果为空，原始入参: ${csv}"
}

# ==================== 参数解析 ====================

enable_thinking="${default_enable_thinking}"
datasets_csv="${default_datasets_csv}"

if [[ $# -ge 1 ]]; then
    case "$1" in
        '') ;;
        true|TRUE|True|false|FALSE|False)
            enable_thinking=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
            ;;
        *)
            echo "错误: \$1 enable_thinking 只能是 true 或 false，当前值: $1" >&2
            exit 1
            ;;
    esac
fi

[[ $# -ge 2 && -n "${2:-}" ]] && datasets_csv="$2"
[[ $# -ge 3 ]] && warn "\$3 及之后为预留参数，当前版本忽略: ${*:3}"

datasets=()
parse_datasets_csv "$datasets_csv"

# 注入 enable_thinking
generation_config="${generation_config_template//__ENABLE_THINKING__/${enable_thinking}}"

# ==================== 初始化 ====================

model=${model_path##*/}
[[ -e "$model_path" ]] || die "模型路径 ${model_path} 不存在"

bwtype=$(hostname | sed 's/[0-9].*//' | tr -cd 'A-Za-z')
current_time=$(date +"%Y%m%d_%H%M%S")
logpath="./${bwtype}_${model}_eval/${current_time}__${port}"
mkdir -p "${logpath}"
log_filename="${logpath}/eval_${current_time}_${port}.log"
echo "evalscope_result_dir: ${logpath}"

info "enable_thinking=${enable_thinking}, datasets=${datasets[*]}"
require_json "generation_config" "$generation_config"
probe_best_max_tokens_from_server_info
validate_limit_value "默认 limit" "${limit:-None}"
validate_batch_value "默认 batch" "$batch"

local_ds=
for local_ds in "${!dataset_generation_configs[@]}"; do
    require_json "dataset_generation_configs[${local_ds}]" "${dataset_generation_configs[$local_ds]}"
done
for local_ds in "${!dataset_limits[@]}"; do
    validate_limit_value "dataset_limits[${local_ds}]" "${dataset_limits[$local_ds]}"
done
for local_ds in "${!dataset_batches[@]}"; do
    validate_batch_value "dataset_batches[${local_ds}]" "${dataset_batches[$local_ds]}"
done
for local_ds in "${!dataset_configs_json[@]}"; do
    require_json "dataset_configs_json[${local_ds}]" "${dataset_configs_json[$local_ds]}"
done
unset local_ds

# ==================== 主逻辑 ====================

declare -A dataset_arg_map
declare -A dataset_gen_map
declare -A dataset_limit_map
declare -A dataset_batch_map

for i in "${!datasets[@]}"; do
    dataset="${datasets[$i]}"

    if ! local_path=$(get_dataset_path "$dataset" "$i"); then
        die "数据集 '${dataset}' 路径解析失败"
    fi
    local_path="${local_path%/}"
    [[ -d "$local_path" ]] || die "数据集 '${dataset}' 路径不存在: ${local_path}"

    dataset_arg_map["$dataset"]="$(build_dataset_arg_entry \
        "$dataset" "$local_path" \
        "${dataset_configs[$dataset]:-}" \
        "${dataset_configs_json[$dataset]:-}")"
    dataset_gen_map["$dataset"]="$(clamp_generation_config_max_tokens \
        "$dataset" "$(get_generation_config "$dataset")")"
    dataset_limit_map["$dataset"]="$(get_dataset_limit "$dataset")"
    dataset_batch_map["$dataset"]="$(get_dataset_batch "$dataset")"
    require_json "数据集 '${dataset}' 合并后的 generation_config" "${dataset_gen_map[$dataset]}"
done

# 按 CSV 顺序做相邻同配置切段：硬约束保序，相邻且 (gen,limit,batch) 相同才合并
run_seg_datasets=()
run_seg_cfgs=()
run_seg_limits=()
run_seg_batches=()
_cur_key=""
_cur_datasets=()
for dataset in "${datasets[@]}"; do
    _ds_key="${dataset_gen_map[$dataset]}"$'\037'"${dataset_limit_map[$dataset]}"$'\037'"${dataset_batch_map[$dataset]}"
    if [[ -n "$_cur_key" && "$_ds_key" == "$_cur_key" ]]; then
        _cur_datasets+=("$dataset")
        continue
    fi
    if [[ -n "$_cur_key" ]]; then
        run_seg_datasets+=("${_cur_datasets[*]}")
        run_seg_cfgs+=("${_cur_key%%$'\037'*}")
        _seg_rest="${_cur_key#*$'\037'}"
        run_seg_limits+=("${_seg_rest%%$'\037'*}")
        run_seg_batches+=("${_seg_rest#*$'\037'}")
    fi
    _cur_key="$_ds_key"
    _cur_datasets=("$dataset")
done
if [[ -n "$_cur_key" ]]; then
    run_seg_datasets+=("${_cur_datasets[*]}")
    run_seg_cfgs+=("${_cur_key%%$'\037'*}")
    _seg_rest="${_cur_key#*$'\037'}"
    run_seg_limits+=("${_seg_rest%%$'\037'*}")
    run_seg_batches+=("${_seg_rest#*$'\037'}")
fi
unset _cur_key _cur_datasets _ds_key _seg_rest
[[ ${#run_seg_datasets[@]} -gt 0 ]] || die "评测切段结果为空"

echo "运行基准测试，日志保存到: ${log_filename}"
for seg_i in "${!run_seg_datasets[@]}"; do
    cfg="${run_seg_cfgs[$seg_i]}"
    group_limit="${run_seg_limits[$seg_i]}"
    group_batch="${run_seg_batches[$seg_i]}"
    build_limit_args "$group_limit"

    read -ra group_datasets <<< "${run_seg_datasets[$seg_i]}"
    [[ ${#group_datasets[@]} -gt 0 ]] || die "评测分组数据集为空"

    entries=()
    for d in "${group_datasets[@]}"; do
        [[ -n "${dataset_arg_map[$d]:-}" ]] || die "找不到数据集 '${d}' 的 dataset-args"
        entries+=("${dataset_arg_map[$d]}")
    done
    datasets_args="{$(IFS=,; printf '%s' "${entries[*]}")}"

    info "评测段 $((seg_i + 1))/${#run_seg_datasets[@]}: ${group_datasets[*]}"
    info "limit: ${group_limit}"
    info "batch: ${group_batch}"
    info "generation-config: ${cfg}"
    info "dataset-args: ${datasets_args}"
    require_json "dataset-args" "$datasets_args"

    set +e
    evalscope eval \
        --model "${model_path}" \
        --api-url "http://${ip}:${port}/v1" \
        --api-key EMPTY \
        --eval-type openai_api \
        --eval-batch-size "$group_batch" \
        "${limit_args[@]}" \
        --datasets "${group_datasets[@]}" \
        --dataset-args "${datasets_args}" \
        --generation-config "${cfg}" \
        --stream \
        --seed 42 \
        --work-dir "${logpath}" \
        2>&1 | tee -a "${log_filename}"
    _pipe_status=("${PIPESTATUS[@]}")
    set -e

    if [[ "${_pipe_status[0]}" -ne 0 ]]; then
        echo "错误: evalscope 评测失败 (exit=${_pipe_status[0]})，数据集: ${group_datasets[*]}" >&2
        exit "${_pipe_status[0]}"
    fi
    if [[ "${_pipe_status[1]}" -ne 0 ]]; then
        echo "错误: 写日志失败 (tee exit=${_pipe_status[1]})" >&2
        exit "${_pipe_status[1]}"
    fi
done
unset _pipe_status seg_i

[[ -f "${log_filename}" ]] || die "日志文件 ${log_filename} 未创建"
echo "基准测试完成"
