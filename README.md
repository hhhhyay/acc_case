# acc_case

发版镜像质检用例集（**纯质检，不修，不绕过**）。

当前覆盖：`libhipblaslt.so.0.10` BF16 静默算错专项。后续可扩展其他发现。

---

## 仓库结构

```
acc_case/
├── README.md                       总览 + 流程 + 判定口径
├── .gitignore
├── blaslt_qc/                       libhipblaslt 专项
│   ├── step1_unit.py                Step 1 金标准（纯 PyTorch，零 vLLM 依赖）
│   ├── step2_feature_slice.py       Step 2 场景化探测（VL patch / ASR encoder）
│   ├── step3_release_eval.py        Step 3 端到端发版验收（vLLM 服务 + 评测数据集）
│   └── README.md
└── release_eval_datasets/           发版评测集字段约定 & 样例模板
    ├── README.md
    ├── humaneval.jsonl
    ├── gpqa_diamond.jsonl
    ├── real_world_qa.jsonl
    ├── math_vista.jsonl
    └── wenet_speech.jsonl
```

---

## 三层发版验收流程

### Step 1 — 金标准（必跑，~30 秒）

**谁跑**：镜像入库前，镜像负责人在 BW1100 + BW1000 各跑一次。

```bash
python3 step1_unit.py --json step1_bw1100.json  2>&1 | tee step1_bw1100.log
python3 step1_unit.py --json step1_bw1000.json  2>&1 | tee step1_bw1000.log
```

**通过标准（硬指标）**：
- 触发窗口 `addr%65536 ∈ [0x0040, 0x0080)` 内所有 15 shape × 4 offset 组合 **全部 PASS**
- 窗口外也要全部 PASS

**退出码**：0=PASS，1=FAIL，2=环境异常

### Step 2 — 场景化探测（必跑，~1 分钟）

**谁跑**：Step 1 通过后，在目标节点上跑一次。

```bash
python3 step2_feature_slice.py --json step2_vl_asr.json  2>&1 | tee step2_vl_asr.log
```

**覆盖**：13 个 VL/ASR BF16 profile 的 LayerNorm+Linear / patch projection / allocator 复用场景。

**通过标准**：每个 profile 的触发窗口内 **全部 PASS**。

**退出码**：0=PASS，1=FAIL

### Step 3 — 端到端发版验收（跑 vLLM 服务）

**谁跑**：镜像入库后，发版责任人启动 vLLM 服务，对接评测集。

```bash
# 启服务
docker run --gpus all -p 8000:8000 \
  harbor.sourcefind.cn:5443/hcu/admin/base/vllm:<your-tag> \
  vllm serve /model/Qwen3-VL-30B-A3B-Instruct \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.85 \
    --trust-remote-code --host 0.0.0.0 --port 8000

# 跑验收
python3 step3_release_eval.py \
    --base-url http://127.0.0.1:8000 \
    --model /model/Qwen3-VL-30B-A3B-Instruct \
    --dataset-dir /data/release_eval \
    --image-dir /data/release_eval/images \
    --audio-dir  /data/release_eval/audios \
    --subset all --max-samples 20 \
    --json-out step3_eval.json  2>&1 | tee step3_eval.log
```

**通过标准**：每个已识别指标 **80%+ 样本**启发式质量分 ≥ 阈值。

**退出码**：0=全部 PASS，1=有指标 FAIL，2=服务不可用

---

## 🎯 发版验收总判定

| 环节 | 退出码 | 不通过则 |
|------|--------|----------|
| Step 1 BW1100 + BW1000 各跑一次 | 两个都是 0 → 通过 | 🔴 镜像不入库 |
| Step 2 场景化探测 | 0 → 通过 | 🔴 镜像不入库 |
| Step 3 端到端数据集验收 | 0 → 通过 | 🔴 镜像不发布 |

**任一环节退出码非 0** → 直接暴露问题，**不修、不绕过、不 LD_LIBRARY_PATH 覆盖**，发版评审里明确标记"镜像不合格"。

---

## 故障背景（2026-12-16 报告）

- **故障库**：`libhipblaslt.so.0.10`（SHA-256 `befed8d0...`）
- **触发硬件**：BW1101（gfx938）、BW1100、BW1000（同架构 Blackwell/MI300）
- **触发条件**：BF16 + `hipblaslt` 后端 + `addr%65536 ∈ [0x0040, 0x0080)`
- **不触发**：FP8/INT8/INT4 量化激活、常规纯文本 vLLM 最佳实践
- **重灾区**：VL patch 特征切片、ASR encoder、rank=32 LoRA 微调

详细报告见飞书：https://kcnm6g5dkw5p.feishu.cn/wiki/Ar8EwzhQyiaFBgkdzmlcovQBnWe
