# 官方 cookbook 用例自动化验收

自动识别模型系列 → 跑对应官方 curl smoke cases → 判定 → 汇总报告。

覆盖 10+ 主流发版系列，每个系列 4-6 条核心用例（从飞书《发版官方用例统一整理》MD 文档提炼）。

---

## 快速上手

服务已经起好的情况下，**只需要给 URL**——模型身份、系列、模态能力全部从服务自取：

```bash
bash run_official_cases.sh --url http://127.0.0.1:8000/v1
```

脚本会依次自动完成：

```
① 请求 /v1/models        → 拿到 id 与 root（vLLM/SGLang 都会返回）
② 用 id 识别系列          → 如 Qwen3-VL-4B-Instruct → qwen_vl
③ 读 root/config.json    → 探测 image / video / audio 能力
④ 跑该系列用例并出报告
```

`root` 若在宿主机不可读（容器内路径 `/models/xxx`），会按 basename 到
`/models`、`/data/opendas/DL_DATA/llm-models` 等常见根目录下自动查找。

### 什么时候需要手工指定

| 参数 | 何时需要 |
|------|----------|
| `--model PATH` | root 不可读、且不在常见根目录下时补充 |
| `--series NAME` | 服务自报名字无法识别（如自建别名 `my-ft-model`）时强制指定 |
| `--vision/--audio yes\|no` | config.json 无法读取时强制声明能力 |
| `--backend sglang` | 服务是 SGLang（影响 `reasoning_effort` 位置和专有用例） |

### 常用命令

```bash
# vLLM 全量
bash run_official_cases.sh --url http://127.0.0.1:8000/v1 --backend vllm

# SGLang 全量
bash run_official_cases.sh --url http://127.0.0.1:30000/v1 --backend sglang

# 快速冒烟（只跑基础对话）
bash run_official_cases.sh --url http://127.0.0.1:8000/v1 --only basic

# 无外网节点
bash run_official_cases.sh --url http://127.0.0.1:8000/v1 --media-mode offline

# 要真验视频
bash run_official_cases.sh --url http://127.0.0.1:8000/v1 --media-mode dir --media-dir ./media

# 服务自报名字识别不了时强制指定
bash run_official_cases.sh --url http://127.0.0.1:8000/v1 --series qwen
```

## vLLM 与 SGLang 的差异处理

| 差异点 | vLLM | SGLang | 脚本处理 |
|--------|------|--------|----------|
| 默认端口 | 8000 | 30000 | 自查 `--url`，不强制 |
| `reasoning_effort` 位置 | `chat_template_kwargs` 内 | **请求顶层字段** | `sglang_override` 自动搬到顶层 |
| `top_k` / `min_p` / `repetition_penalty` | 视模型而定 | 顶层扩展参数 | SGLang 专有用例直接放顶层 |
| Hy3 `reasoning_effort=max` | — | **拒绝**（4xx） | 负向用例，期望 4xx 即 PASS |
| Qwen4 `enable_thinking=false` + `reasoning_effort` 冲突 | — | **报错拒绝** | 负向用例 + `model_match: qwen4` 限定 |

负向用例用 `"expect": {"http_in": [400, 422, 500]}` 声明，服务端**正确拒绝**才算 PASS。

## 用例自动适配（避免误报）

真实环境验证中发现两类误报，已用自动适配解决：

| 场景 | 处理 |
|------|------|
| Qwen4 专属负向行为套到 Qwen3 上 | `model_match` 正则限定，不匹配则 SKIP 并注明原因 |
| 纯文本模型（如 GLM-4.7-Flash）跑多模态用例 | 读 `config.json` 自动探测视觉能力，不支持则 SKIP |

```bash
# 视觉能力默认 auto 探测（--model 目录下 config.json）
bash run_official_cases.sh --model /model/GLM-4.7-Flash --url http://127.0.0.1:8000/v1

# 也可强制指定
bash run_official_cases.sh --model ... --url ... --vision yes   # 强制跑多模态
bash run_official_cases.sh --model ... --url ... --vision no    # 强制跳过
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

## 多模态覆盖（文本 / 图片 / 视频 / 音频）

用例与官方文档 C-04 一致，用 OpenAI 标准多 part content：

| 模态 | 请求形态 | 素材来源 |
|------|----------|----------|
| 文本 | `{"type":"text","text":...}` | 内置提示词 |
| 图片 | `{"type":"image_url","image_url":{"url":...}}` | 官方示例 URL / 内嵌 base64 / 本地文件 |
| 视频 | `{"type":"video_url","video_url":{"url":...}}` | 官方示例 URL / 本地文件 |
| 音频 | `{"type":"audio_url","audio_url":{"url":...}}` | 官方示例 URL / 内嵌 WAV / 本地文件 |

### 素材模式 `--media-mode`

| 模式 | 说明 | 适用 |
|------|------|------|
| `official`（默认） | 严格用 MD 文档里的官方示例 URL | 有外网环境 |
| `offline` | 图片/音频用内嵌 base64（官方同样支持，见 MD 第 84/338 行）；**视频无内嵌，自动 SKIP** | 评测节点无外网 |
| `dir` | 从 `--media-dir` 读 `test.png` / `test.mp4` / `test.wav` 转 base64 | 需要真实验证视频时 |

```bash
# 无外网节点（h20-6 等）
bash run_official_cases.sh --model /model/Qwen3-VL-4B-Instruct --url http://127.0.0.1:8000/v1 --media-mode offline

# 需要验证视频，准备本地素材
bash run_official_cases.sh --model /model/Qwen3-VL-4B-Instruct --url ... --media-mode dir --media-dir ./media
```

### 模态能力自动探测

`--media-mode` 之外，脚本会读模型 `config.json` 判断**模型本身**支不支持该模态，不支持就 SKIP，不产生误报：

| 模型 | 探测结果 | 依据 |
|------|----------|------|
| Qwen3-4B | 全 False | `Qwen3ForCausalLM`，无 vision_config |
| Qwen3.5-9B | image/video True | `Qwen3_5ForConditionalGeneration` + vision_config |
| Qwen2.5-Omni-7B | 全 True | `Qwen2_5OmniModel`（omni 含音频） |
| Qwen3-VL-4B-Instruct | image/video True | `Qwen3VLForConditionalGeneration` |
| DeepSeek-R1-Distill-Qwen-32B | 全 False | `Qwen2ForCausalLM` |
| Hy4-flash-FP8 | image/video True | `HYV4FlashForConditionalGeneration` + vision_config |

可强制覆盖：`--vision yes|no`、`--audio yes|no`。

## 真实验证记录（h20-6，2026-12-17/18）

在 h20-6（8× H20-3e 143GB）上用真实模型 + 真实推理框架跑通：

| 后端 | 版本 | 模型 | GPU | 端口 | 识别系列 | 结果 |
|------|------|------|-----|------|----------|------|
| vLLM | 0.35.0 | Qwen3-4B | 0 | 18000 | `qwen` | 5 PASS / 0 FAIL / 1 SKIP |
| SGLang | 0.5.21 | Qwen3-4B | 1 | 18001 | `qwen` | 6 PASS / 0 FAIL / 2 SKIP |
| vLLM | 0.35.0 | GLM-4.7-Flash | 2 | 18002 | `glm` | 4 PASS / 0 FAIL / 1 SKIP |
| vLLM | 0.35.0 | Qwen3-VL-4B-Instruct | 0 | 18010 | `qwen_vl` | 4 PASS / 0 FAIL / 0 SKIP |
| vLLM | 0.35.0 | DeepSeek-R1-Distill-Qwen-32B | 1 | 18011 | `deepseek` | 5 PASS / 0 FAIL / 1 SKIP |
| vLLM | 0.35.0 | Qwen3.5-9B | 2 | 18012 | `qwen` | 5 PASS / 0 FAIL / 1 SKIP |
| vLLM | 0.35.0 | MiMo-V2.6-Flash-RL | 0-1 | 18020 | `mimo` | 4 PASS / 0 FAIL / 0 SKIP |
| vLLM | 0.35.0 | MiniMax-M2.5 | 2-3 | 18021 | `minimax` | 4 PASS / 0 FAIL / 0 SKIP |
| vLLM | 0.35.0 | Hy4-flash-FP8 | 4-7 | 18022 | `hy` | 4 PASS / 0 FAIL / 1 SKIP |
| vLLM | 0.35.0 | Qwen3-VL-4B-Instruct | 0 | 18040 | `qwen_vl` | 5 PASS / 0 FAIL（含图片+视频） |
| vLLM | 0.35.0 | Qwen2.5-Omni-7B | 1 | 18041 | `qwen` | 8 PASS / 0 FAIL / 1 SKIP（文本+图片+视频+音频） |

验证覆盖：系列自动识别、`enable_thinking` 开关、`reasoning_effort` 三档、
SGLang 顶层 `reasoning_effort` + `top_k`/`presence_penalty` 扩展参数、
多模态 `image_url`（内嵌 base64）、`/v1/models` 端点、
模型限定用例正确 SKIP、纯文本模型多模态用例正确 SKIP。

## 参数表


| 参数 | 说明 | 默认 |
|------|------|------|
| `--url` | 服务 URL（含 `/v1`），**唯一必填** | — |
| `--backend` | `vllm` / `sglang`，决定 SGLang 专有用例与参数形态 | `vllm` |
| `--model` | 本地模型目录，仅作 root 不可读时兜底 | 自动从 `/v1/models` 取 |
| `--series` | 强制指定系列，跳过自动识别 | 自动 |
| `--only` | `all` / `basic` / `endpoints` | `all` |
| `--timeout` | 单条 case 请求超时秒数 | `60` |
| `--media-mode` | `official` / `offline` / `dir` | `official` |
| `--media-dir` | `--media-mode dir` 时的素材目录 | — |
| `--vision` | `auto` / `yes` / `no` | `auto` |
| `--audio` | `auto` / `yes` / `no` | `auto` |

退出码：`0` = 全 PASS 或 仅 SKIP，`1` = 有 FAIL，`2` = 服务不可达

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
