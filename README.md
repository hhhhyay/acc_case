# acc_case

发版镜像质检用例集（**纯质检，不修，不绕过**）。

当前覆盖：`libhipblaslt.so.0.10` BF16 静默算错专项。后续可扩展其他发现。

---

## Clone 方式

仓库已公开（Public），不需要 GitHub 账号或代理加速镜像，以下任选其一：

```bash
# 1. 直连
git clone https://github.com/hhhhyay/acc_case.git

# 2. GitHub 加速镜像（国内网络直连 GitHub 较慢时，任选一个）
git clone https://ghfast.top/https://github.com/hhhhyay/acc_case.git
git clone https://ghproxy.com/https://github.com/hhhhyay/acc_case.git
git clone https://mirror.ghproxy.com/https://github.com/hhhhyay/acc_case.git
git clone https://gh-proxy.com/https://github.com/hhhhyay/acc_case.git

# 3. Gitee 镜像（如果有人同步了的话）
git clone https://gitee.com/hhhhyay/acc_case.git

# 4. 有代理时直接用（临时，clone 完自动失效）
git clone -c http.proxy=http://<host>:<port> \
        -c https.proxy=http://<host>:<port> \
        https://github.com/hhhhyay/acc_case.git
```

如果要从服务器/节点上 clone，加速镜像通常最稳：
```bash
# BW 节点上（大概率外网不稳定）
git clone https://ghfast.top/https://github.com/hhhhyay/acc_case.git
```

---

## 仓库结构

```
acc_case/
├── README.md                       总览 + 流程 + 判定口径
├── .gitignore
├── blaslt_qc/                       libhipblaslt 专项
│   ├── step1_unit.py                Step 1 金标准（纯 PyTorch，零 vLLM 依赖）
│   ├── step2_feature_slice.py       Step 2 场景化探测（VL patch / ASR encoder）
│   ├── step3_eval_scope/            Step 3 正式发版验收（EvalScope bash，必用）
│   │   ├── release_eval.sh       发版验收裁剪版
│   │   ├── evalscope_more_client.sh     完整版模板
│   │   └── ...
│   ├── step3_release_eval.py        Step 3 快速 smoke（DEPRECATED，手动检查用）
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

### Step 3 — 端到端发版验收（EvalScope，必用）

**谁跑**：vLLM/SGLang 服务已在容器内启动好，发版责任人进容器用 EvalScope 对接发版表格里的标准评测集。

**前置**：容器已进入，服务已起（`http://127.0.0.1:<port>`），EvalScope 已安装
```bash
pip install evalscope -i https://pypi.mirrors.ustc.edu.cn/simple/ --trusted-host pypi.mirrors.ustc.edu.cn
```

**改配置**（`blaslt_qc/step3_eval_scope/release_eval.sh` 顶部三个值）：
```bash
model_path="/model/qwen3.5/Qwen3.5-35B-A3B"   # ← 改成你的模型
port=8835                                      # ← 改成服务实际端口
base_data_path="/das_dataset/eval_datas"
```

**跑验收**（进容器后）：
```bash
cd /path/to/acc_case/blaslt_qc/step3_eval_scope/

# 默认：humaneval / gpqa_diamond / real_world_qa / math_vista / wenet_speech
bash release_eval.sh

# enable_thinking=true → 推理模型
bash release_eval.sh true

# 指定子集
bash release_eval.sh false "humaneval,gpqa_diamond,math_vista"
```

**EvalScope 自动能力**（脚本内置）：
- 从 SGLang `/server_info` 或 vLLM `/v1/models` 探测服务端容量 → 钳制 max_tokens 到 92%
- 相邻同配置数据集切段合并
- 按数据集覆盖 batch / generation_config / dataset-args

**退出码**：0=所有数据集跑完且无 crash；非 0=有数据集 FAIL 或 evalscope 异常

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
