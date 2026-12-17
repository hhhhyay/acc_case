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

| 系列名 | 识别关键字 | 用例数 | 特征 |
|--------|-----------|-------|------|
| `glm` | `zai-org/`, `glm-5.3/5.2/5.1/5`, `glm-4.7`, `glm-ocr` | 25 | reasoning_effort 三档 + image/video + OCR 贪心 |
| `deepseek` | `deepseek-v4/v3/r1`, `dpsk-` | 25 | reasoning_effort **数值化** (1-100) + thinking 默认 ON + DSML tool call |
| `qwen` | `qwen3.5/3.6/3.8/3/2.5`, `qwen4-35b` | 29 | `enable_thinking` bool + 两套采样 + SGLang 顶层 effort/top_k |
| `qwen_coder` | `qwen3-coder` | 19 | `qwen3_coder` 工具解析器 + 代码生成 |
| `qwen_vl` | `qwen3-vl`, `qwen2.5-vl` | 22 | Multimodal image/video/audio |
| `qwen_asr` | `qwen3-asr` | 5 | `audio_url` + Transcriptions API（multipart） |
| `qwen_reranker` | `reranker`, `bge-reranker` | 4 | `/v1/rerank` + 概率分降序断言 |
| `qwen_embedding` | `embedding` | 4 | `/v1/embeddings` + 维度一致性断言 |
| `kimi` | `kimi-k2/k3`, `moonshotai/kimi` | 22 | reasoning_effort low/high/max (恒思考) + 读图 |
| `minimax` | `minimax-m3/m2.5/m2.7/m3.1` | 23 | thinking_mode 三档 + M3.1 五档 effort + 图文交错 |
| `mimo` | `mimo-v2`, `xiaomi-mimo` | 24 | enable_thinking bool + 原生全模态（图/视频/音频） |
| `hy` | `hunyuan`, `tencent-hy` | 25 | reasoning_effort high/no_think + 图 + 视频(fps=2) |
| `gemma` | `gemma-4`, `google/gemma` | 19 | enable_thinking bool |
| `step` | `step-5`, `stepfun` | 21 | reasoning_effort low/medium/high + image_url |
| `ling` | `ling-1t`, `inclusionai/ling` | 19 | enable_thinking bool |
| `image_gen` | `glm-image`, `h3-image`, `flux`, `wan-2` | 4 | chat 生图 t2i/i2i + 官方采样 0.9/0.75 |
| `vllm_omni` | `omni`, `minicpm-o`, `cosmos3`, `bagel` | 11 | vLLM-Omni：`modalities` 文本/音频输出 + 4 种 query-type |
| `omni_tts` | `qwen3-tts`, `cosyvoice`, `chatterbox` | 2 | vLLM-Omni TTS：`/v1/audio/speech` 二进制音频 |
| `generic` | 所有无法匹配的 | 9 | 基础 chat + models 端点 + 通用结构化 |

合计 **310 条**（`python3 -c "import run_cases; print(sum(len(v) for v in run_cases.CASES_BY_SERIES.values()))"`）。

`identify_model.py` 可单独测试：

```bash
python3 identify_model.py --json /model/Qwen3.5-35B-A3B
python3 identify_model.py --json deepseek-ai/DeepSeek-V4.1-Flash-1017
python3 identify_model.py --json zai-org/GLM-5.3-Flash
python3 identify_model.py --json /model/mystery-model-999
```

---

## MD 文档覆盖对照表

以 `发版官方用例统一整理_vLLM与SGLang.md` 为唯一来源，逐节对应：

| MD 章节 | 内容 | 对应用例 | 覆盖 |
|---|---|---|---|
| §2 C-01 | Reasoning 档位 / thinking_ 开关 / 字段分离 | `think_on` `think_off` `think_low` `think_high` `think_max` `no_think` `skip_think_high` `think_disabled` `think_enabled` `think_adaptive_default` `effort_none_off` `effort_five_gears` | ✅ |
| §2 C-02 | 基础对话 / 多轮 / `GET /v1/models` | `basic_chat*` `multi_turn` `models_endpoint` | ✅ |
| §2 C-03 | 官方推荐采样 | `sampling_official` `sampling_two_modes` `t2i_sampling` | ✅ |
| §2 C-04 | Multimodal 输入 | `multimodal_image` `multimodal_video` `multimodal_audio` `ocr_greedy` | ✅ |
| §2 C-05 | Tool calling | `tool_calling` `tool_result_roundtrip` `stream_tool_calls` | ✅ |
| §2 C-06 | Structured output 四种约束 | `structured_json_schema` `structured_choice` `structured_ebnf` `structured_regex` `structured_structural_tag` | ✅ |
| §2 C-07 | 专项端点 | `rerank_basic` `rerank_order` `embeddings_basic` `embeddings_dim` `chat_audio_url` `transcriptions_api` `t2i_chat` `i2i_chat` `decisions_endpoint` | ✅ |
| §3.1~§3.10 | vLLM 各系列 Recipes | 见上表各系列用例 | ✅ |
| §3.1.6 | GLM-OCR 贪心（temperature=0） | `ocr_greedy`（`model_match: glm-ocr`） | ✅ |
| §3.2.3 | V3.1 hybrid 多轮切 non-thinking | `hybrid_history_non_think` | ✅ |
| §3.3.6 | Qwen3-Coder | 独立系列 `qwen_coder` | ✅ |
| §4.1~§4.12 | SGLang Cookbook 各系列 | 系列用例 + `backends: ["sglang"]` 专有项 | ✅ |
| §4.5 | Kimi-K3 low/high/max 三档 | `think_low` `think_high` `think_max` | ✅ |
| §4.8 | Hy3 `max` 档被拒绝 | `sglang_reject_effort_max` | ✅ |
| §5.1① | 非流式 `separate_reasoning=true` | `separate_reasoning` | ✅ |
| §5.1② | 流式 SSE 分轨 | `stream_reasoning_split` | ✅ |
| §5.1③ | `stream_reasoning=false` | `stream_stream_reasoning_off` | ✅ |
| §5.1④ | 关闭分离（反向） | `separate_reasoning_off` | ✅ |
| §5.2 | Tool parser 标准四步 | `tool_calling`(1) `stream_tool_calls`(2) `tool_result_roundtrip`(3+4) | ✅ |
| §5.3① | JSON Schema | `structured_json_schema` | ✅ |
| §5.3② | EBNF | `structured_ebnf` | ✅ |
| §5.3③ | Regex | `structured_regex` | ✅ |
| §5.3④ | Structural Tag | `structured_structural_tag` | ✅ |
| §5.4① | 软提示 `chat_template_kwargs.thinking_budget` | `thinking_budget_soft` | ✅ |
| §5.4② | strict thinking `custom_params.thinking_budget` | `thinking_budget_strict` | ✅ |
| §6 矩阵专项 | 默认值陷阱 / 边界 / 负向 | `negative_effort_fallback` `negative_dfly_reject_grammar` `boundary_small_max_tokens` `sglang_conflict_thinking_off_vs_effort` `boundary_small_max_tokens` | ✅ |
| §7 | 执行顺序（冒烟 → 档位 → 采样 → 多模态 → 工具 → 结构化 → 专项） | `--only basic` / `--only all` 两阶段 | ✅ |

**不纳入 HTTP 用例（部署态/离线口径，需夹具另测）**：§3.3.7③ 离线引擎 `LLM.chat`、
§5.4③ custom logit processor、§5.4「temperature=0 两轮对比」预算生效校验、
§5.5 投机解码接受率 / 量化 KV / LoRA / PD 分离 / HiCache / YaRN 长上下文、
§3.3.2 Qwen3.6 超长上下文（需服务端 `--max-model-len` 支撑）、vLLM `bench serve` 性能冒烟。

---

## vLLM-Omni 用例（官方 online_serving）

来源：[Qwen2.5-Omni online serving](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen2_5_omni/)、
[Qwen3-Omni online serving](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/)。
服务启动方式（官方）：`vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091`。

| 用例 | 官方出处 | 判定 |
|---|---|---|
| `omni_chat_text_only` | `modalities: ["text"]` | content 非空 |
| `omni_chat_text_audio` | `modalities: ["text","audio"]` / 默认即 text+audio | `choices[*].message.audio` 非空 |
| `omni_audio_input` | `--audio-path` / query-type=audio | content 非空 |
| `omni_image_input` | `--image-path` | content 非空 |
| `omni_video_input` | `--video-path` | content 非空 |
| `omni_mixed_modalities` | query-type=`mixed_modalities`（图+音+文） | content 非空 |
| `omni_multi_audios` | query-type=`multi_audios`（单请求多段音频） | content 非空 |
| `omni_use_audio_in_video` | query-type=`use_audio_in_video` | content 非空 |
| `omni_stream_text` | Stream Output（当前仅文本支持流式） | SSE content 非空 |
| `speech_tts`（`omni_tts`） | TTS 模型 `/v1/audio/speech` | 200 + `audio/*` + 字节数 ≥ 2000 |

能力缺失自动降级：

- 上游 `vllm/vllm-openai` 镜像能跑 Omni 模型的**输入侧**（图/视频/音频/混合），但**不产出语音**；
  此时 `omni_chat_text_audio` 转 SKIP 并提示需要 vLLM-Omni 镜像，而不是 FAIL。
- `/v1/audio/speech` 不存在（404）时 `speech_tts` 转 SKIP。
- 纯 TTS 服务不挂 chat 类通用用例（`omni_tts` / reranker / embedding 均排除 `multi_turn`）。

> 已知环境问题：节点上的 `vllm/vllm-omni:v0.29.0rc1` 内置 vLLM 0.28，启动即报
> `ModuleNotFoundError: vllm.entrypoints.launchers`，需换匹配版本镜像（无外网环境需预先导入）。

---

## 判定逻辑

每条 case 自动执行 curl，判定规则：

| 字段 | 含义 |
|------|------|
| `HTTP=200` | 请求成功 |
| `content_nonempty` | `message.content` 非空（多模态可能是 list） |
| `reasoning_nonempty` | `message.reasoning_content` 非空（thinking 模型才设） |
| `tool_calls_present` | `message.tool_calls` 存在（tool calling 用例） |
| `content_in` | 输出必须命中允许集合（枚举约束） |
| `content_not_contains` | 输出不得含指定子串（如 non-thinking 不得带 `<think`） |
| `regex_match` / `regex_search` | 输出全匹配 / 包含匹配（Regex、EBNF 约束） |
| `json_schema` | 输出解析后逐字段校验 schema |
| `finish_reason_in` | finish_reason 必须在指定集合里 |
| `sse_reasoning_before_content` / `sse_no_reasoning` / `sse_tool_calls_valid` | 流式分轨与增量工具调用 |
| `rerank_results_count` / `rerank_desc` | `/v1/rerank` 结果数与概率分降序 |
| `embeddings_count` / `embeddings_dim_consistent` | `/v1/embeddings` 向量数与维度一致性 |
| `http_in` | 负向用例：期望 4xx 拒绝 |

思考模型的 `max_tokens` 下限：官方示例常给 256/512，思考链会把预算吃满导致 `content` 为空。
对"要求正文非空"的用例，`max_tokens` 低于 `TOKEN_FLOOR`（3072）时自动抬到下限并打印
`[INFO] N 条用例的 max_tokens 抬到 3072`；期望 `length` 截断的边界用例、或声明
`no_token_floor: True` 的用例不干预。

SKIP 条件：
- 用例自己声明了 `skip_reason`（比如 tool calling 需额外 parser 参数）

---

## 自检（不需要 GPU / 真实模型）

仓库自带零依赖 mock 服务和自检脚本，可在任意机器上验证工具链本身是否正确：

```bash
cd official_cases
python selftest.py
# 期望输出: 19 系列（vllm + sglang 两个后端）全部 PASS，总计 FAIL = 0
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
| vLLM | 0.35.0 | Qwen3-4B | 0 | 18060 | `qwen` | 17 PASS / 0 FAIL / 12 SKIP（299 用例版全量） |
| SGLang | 0.5.21 | Qwen3-4B | 1 | 18070 | `qwen` | 21 PASS / 0 FAIL / 8 SKIP（§5.1~§5.4 的 sglang 专有项全通过） |
| vLLM | 0.35.0 | Qwen3-VL-4B-Instruct | 2 | 18080 | `qwen_vl` | 13 PASS / 0 FAIL / 9 SKIP（图片+视频 + 结构化/多轮） |
| vLLM | 0.35.0 | Qwen2.5-Omni-7B | 0 | 18090 | `vllm_omni` | 10 PASS / 0 FAIL / 1 SKIP（音频输出需 vLLM-Omni 镜像） |
| vLLM | 0.35.0 | Qwen3-Omni-30B-A3B-Instruct | 1-2 | 18101 | `vllm_omni` | 10 PASS / 0 FAIL / 1 SKIP（图/视频/音频/混合/多音频/流式） |
| vLLM | 0.35.0 | Qwen3.8-27B | 4 | 18104 | `qwen` | 28 PASS / 1 FAIL / 4 SKIP（FAIL：模型输出 XML 风格工具调用，服务端挂 hermes 不匹配） |
| vLLM | 0.35.0 | GLM-4.7-Flash | 7 | 18106 | `glm` | 8 PASS / 0 FAIL / 17 SKIP（无 --reasoning-parser、无 vision、parser 未开） |
| vLLM | 0.35.0 | DeepSeek-V4.1-Flash | 0,3,5,6 (TP=4) | 18107 | `deepseek` | 13 PASS / 1 FAIL / 11 SKIP（FAIL：DSML 工具调用需 `--tool-call-parser deepseek_v41`） |

未真机覆盖：`qwen_asr`（`/v1/audio/transcriptions`）、`qwen_reranker`、`qwen_embedding`、`omni_tts`
——节点 `/data/opendas/DL_DATA/llm-models` 下没有 ASR / reranker / embedding 模型，
TTS（Qwen3-TTS-12Hz-1.7B）架构仅 vLLM-Omni 镜像支持而该镜像版本错配。
这三类目前由 `selftest.py` 的 mock 端到端校验（`transcriptions_api` / `rerank_order` / `embeddings_dim` / `speech_tts` 均 PASS），
模型导入节点后可直接 `--base-url` 一条命令复验。

多模型验证中暴露的三类"环境/配置"问题（用例已内置诊断，不算镜像缺陷）：

| 现象 | 根因 | 处理 |
|---|---|---|
| `reasoning_content` 为空 | 服务端没加 `--reasoning-parser` | 转 SKIP 并提示；需强校验加 `--strict-reasoning` |
| `tool_calls` 为空但 content 有 `<tool_call>` | 模型输出 XML 风格，服务端挂的是 JSON 风格 parser | 判 FAIL + 提示 parser 与模板不匹配 |
| `message.audio` 为空 | 上游 `vllm-openai` 镜像不产语音（需 vLLM-Omni） | 转 SKIP |

已知坑（用例已内置提示）：Instruct 非思考模型如果服务端误加 `--reasoning-parser`，
整段回答会被判成 reasoning、`content` 为 null，用例会报
`content 为空（正文为空但 reasoning 非空：检查服务端 --reasoning-parser 是否与模型匹配）`。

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
| `--strict-reasoning` | `reasoning_content` 为空时判 FAIL（默认按服务未启用 parser 处理，转 SKIP） | 关闭 |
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
