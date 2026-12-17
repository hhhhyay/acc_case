# blaslt_qc — libhipblaslt 专项质检

针对 BW1101 / BW1100 / BW1000 上 `libhipblaslt.so.0.10` BF16 静默算错的发版验收三件套。

## 故障参数（来自飞书报告 2026-12-16）

| 项 | 值 |
|----|----|
| 故障库 SHA | `befed8d041404c2c631bdf881c5b4e36ecb771d4d1ea7bbafa341f5592cd8226` |
| 触发窗口 | `addr % 65536 ∈ [0x0040, 0x0080)` |
| 触发后端 | `hipblaslt` BF16 F.linear |
| 故障形态 | 静默算错 → Top-1 token 翻转 → 奇怪输出/乱码 |
| 报告确认不受影响 | FP8/INT8/INT4 激活、常规纯文本 vLLM 最佳实践推理 |

## 三步质检

```
镜像入库前 ── Step1（金标准）── Step2（场景化）──→ 入库后 ── Step3（端到端）──→ 发版
   │                退出码 0/1        退出码 0/1                    退出码 0/1
   └── 任一非 0 → 暴露问题 → 不入库 / 不发布
```

## 脚本详解

### step1_unit.py — 金标准

零 vLLM / 模型权重依赖，仅需 torch + ROCm。

跑法：
```bash
python3 step1_unit.py --json step1_bw1100.json
python3 step1_unit.py --json step1_bw1000.json
```

覆盖的 shape：
- 5 组 LMHead（包含报告原始复现 shape `1×5120×152064 bias=True`）
- 7 组 VL patch MLP（最小到 1×32→4096，覆盖 rank=32 LoRA）
- 2 组 ASR encoder MLP

偏移点：11 个（窗口内 4 个 + 窗口外 7 个 sanity）

### step2_feature_slice.py — 场景化探测

13 个 profile（11 个 VL BF16 + 2 个 ASR BF16），模拟：
- `LayerNorm + Linear + GELU`（Transformer 子层）
- 单 patch 特征 → projection（VL 特有）
- CUDA caching allocator 回收复用（真实前向中容易制造隐式偏移）

跑法：
```bash
python3 step2_feature_slice.py --json step2_vl_asr.json
```

### step3_release_eval.py — 端到端验收

对接发版表格里定义的评测指标。支持 6 类任务：
- `humaneval`、`gpqa_diamond`、`real_world_qa`、`math_vista`、`wenet_speech`、`retrieval`

**不做**：
- 不 LD_LIBRARY_PATH 覆盖绕过
- 不修复 bug / 不 patch
- 不降低验收阈值

**做**：
- 启发式质量分（重复/非自然字符/输出过短）
- ASR 近似 WER
- 每个指标 80% 样本通过才算 PASS
