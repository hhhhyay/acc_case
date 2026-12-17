# release_eval_datasets — 发版评测集字段约定

每个文件一行一个 JSON 对象（`.jsonl`）。脚本 `step3_release_eval.py` 按文件名自动识别任务类型。

## 文件 → 字段映射

| 文件名 | 必填字段 | 选填字段 | 说明 |
|--------|----------|----------|------|
| `humaneval.jsonl` | `prompt` | `entry_point` | 函数签名 + docstring |
| `gpqa_diamond.jsonl` | `question`, `choices` | `answer` | 4 选 1 多选 |
| `real_world_qa.jsonl` | `question` | `answer` | 开放问答 |
| `math_vista.jsonl` | `question`, `image` | `answer` | `image` 相对路径，配合 `--image-dir` |
| `wenet_speech.jsonl` | `audio`, `transcript` | - | `audio` wav 相对路径，配合 `--audio-dir` |
| `retrieval.jsonl` | `query`, `docs` | - | `docs` 字符串数组 |

## 运行时传入

```bash
python3 step3_release_eval.py \
  --dataset-dir /data/release_eval      # jsonl 所在目录
  --image-dir   /data/release_eval/images   # math_vista 图片根目录（可选）
  --audio-dir   /data/release_eval/audios    # wenet_speech 音频根目录（可选）
  ...
```

路径拼接规则：
- 如果 `jsonl` 里的 `image` / `audio` 字段是**相对路径**（如 `0001.jpg`），脚本用 `--image-dir` / `--audio-dir` + 相对路径拼接
- 如果字段是**绝对路径**（如 `/data/images/0001.jpg`），直接用

## 样例文件

本目录下的 `*.jsonl` 只有 1~3 行示例，跑之前**请替换成发版实际要用的数据**：
- 可以用发版表格里的 NV 基线数据子集
- 也可以用公开评测集的随机抽样（固定 seed）
- 建议每个指标至少 10 题，多模态指标建议 20+
