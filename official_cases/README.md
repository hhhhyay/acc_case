# 官方 cookbook 用例自动化验收

自动识别模型系列 → 跑对应官方 curl smoke cases → 判定 → 汇总报告。

覆盖 10+ 主流发版系列，每个系列 4-6 条核心用例（从飞书《发版官方用例统一整理》MD 文档提炼）。

---

## 快速上手

```bash
# ===== 已经在跑服务，给模型路径就行 =====
bash run_official_cases.sh \
    --model /model/Qwen3.5-35B-A3B \
    --url http://127.0.0.1:8000/v1

# ===== SGLang 服务（端口 30000）=====
bash run_official_cases.sh \
    --model /model/deepseek-v4.1-flash \
    --url http://127.0.0.1:30000/v1

# ===== 跳过自动识别，直接指定系列 =====
bash run_official_cases.sh --series deepseek --url http://127.0.0.1:8000/v1

# ===== 只跑基础用例（跳过 VL 多模态 / Rerank / Embedding）=====
bash run_official_cases.sh --model /model/Qwen3.5-35B-A3B --url http://127.0.0.1:8000/v1 --only basic
```

执行完毕报告在 `reports/<时间戳>_<series>/`：
- `report.json` — 机器可读
- `summary.md` — 人读汇总
- `NN_xxx.raw` — 每条 case 的原始响应

---

## 支持的系列

| 系列名 | 识别关键字 | 核心用例数 | 特征 |
|--------|-----------|-----------|------|
| `glm` | `zai-org/`, `glm-5.3/5.2/5.1/5`, `glm-4.7` | 5 | reasoning_effort 三档 (max/high/low) + Multimodal image |
| `deepseek` | `deepseek-v4/v3/r1`, `dpsk-` | 6 | reasoning_effort **数值化** (1-100) + thinking 默认 ON + DSML tool call |
| `qwen` | `qwen3.5/3.6/3.8/3/2.5`, `qwen4-35b` | 6 | `enable_thinking` bool + 两套采样 (thinking vs instruct) |
| `qwen_vl` | `qwen3-vl`, `qwen2.5-vl` | 4 | Multimodal `image_url` + enable_thinking |
| `qwen_asr` | `qwen3-asr` | 3 | `audio_url` + Transcriptions API |
| `qwen_reranker` | `reranker`, `bge-reranker` | 2 | `/v1/rerank` |
| `qwen_embedding` | `embedding` | 2 | `/v1/embeddings` |
| `kimi` | `kimi-k2/k3`, `moonshotai/kimi` | 4 | reasoning_effort low/high/max (恒思考) |
| `minimax` | `minimax-m3/m2.5/m2.7/m3.1` | 4 | thinking_mode 三档 (enabled/disabled/adaptive) |
| `mimo` | `mimo-v2`, `xiaomi-mimo` | 4 | enable_thinking bool |
| `hy` | `hunyuan`, `tencent-hy` | 4 | reasoning_effort high/no_think |
| `gemma` | `gemma-4`, `google/gemma` | 3 | enable_thinking bool |
| `step` | `step-5`, `stepfun` | 4 | reasoning_effort low/medium/high |
| `ling` | `ling-1t`, `inclusionai/ling` | 3 | enable_thinking bool |
| `generic` | 所有无法匹配的 | 3 | 基础 chat + models 端点 |

`identify_model.py` 可单独测试：

```bash
python3 identify_model.py --json /model/Qwen3.5-35B-A3B
python3 identify_model.py --json deepseek-ai/DeepSeek-V4.1-Flash-1017
python3 identify_model.py --json zai-org/GLM-5.3-Flash
python3 identify_model.py --json /model/mystery-model-999
```

---

## 判定逻辑

每条 case 自动执行 curl，判定规则：

| 字段 | 含义 |
|------|------|
| `HTTP=200` | 请求成功 |
| `content_nonempty` | `message.content` 非空（多模态可能是 list） |
| `reasoning_nonempty` | `message.reasoning_content` 非空（thinking 模型才设） |
| `tool_calls_present` | `message.tool_calls` 存在（tool calling 用例） |
| `finish_reason_in` | finish_reason 必须在指定集合里 |
| `rerank_results_count` | `/v1/rerank` 返回 results 数 |
| `embeddings_count` | `/v1/embeddings` 返回向量数 |

SKIP 条件：
- 用例自己声明了 `skip_reason`（比如 tool calling 需额外 parser 参数）

---

## 自检（不需要 GPU / 真实模型）

仓库自带零依赖 mock 服务和自检脚本，可在任意机器上验证工具链本身是否正确：

```bash
cd official_cases
python selftest.py
# 期望输出: 15 系列全部 PASS，总计 FAIL = 0
```

`selftest.py` 会在同进程内起 mock 服务（`mock_vllm.py`），跑完全部系列的 smoke case，
用于回归验证 `run_cases.py` 的 URL 拼接、判定逻辑、报告目录创建是否正常。

## 参数表


| 参数 | 说明 | 默认 |
|------|------|------|
| `--model` | 模型路径/名称（自动识别用） | — |
| `--url` | 服务 URL（含 `/v1`） | — |
| `--series` | 跳过自动识别，直接指定系列 | 自动 |
| `--only` | `all` / `basic` / `endpoints` | `all` |
| `--timeout` | 单条 case curl 超时秒数 | `60` |

退出码：`0` = 全 PASS 或 仅 SKIP，`1` = 有 FAIL

---

## 文件结构

```
official_cases/
├── identify_model.py    # 模型路径 → 系列识别（纯正则规则）
├── run_official_cases.sh  # Bash 主入口（自动识别 → 调用 Python runner）
├── run_cases.py         # 核心 runner（内嵌所有系列的 smoke cases）
├── report.py            # 汇总成 summary.md
└── README.md
```

cases 直接内嵌在 `run_cases.py` 的 `CASES_BY_SERIES` 字典里——不用外部 JSON 文件，单文件就能跑。
