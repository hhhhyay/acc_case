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

### step3_eval_scope/ — 正式发版验收（EvalScope）

**Step 3 正式走 EvalScope**，Python 版 `step3_release_eval.py` 仅保留作快速 smoke 手动检查用。

#### 两个 bash 脚本

| 脚本 | 用途 |
|------|------|
| `blaslt_release_eval.sh` | 发版验收裁剪版，默认数据集锁定 humaneval / gpqa_diamond / real_world_qa / math_vista / wenet_speech |
| `evalscope_more_client.sh` | 完整版模板（用户现有脚本），支持 thinking 开关、自定义数据集列表、max_tokens 自动钳制 |

#### 前置（进容器后）

```bash
pip install evalscope -i https://pypi.mirrors.ustc.edu.cn/simple/ --trusted-host pypi.mirrors.ustc.edu.cn
```

vLLM / SGLang 服务已在容器内启动好，端口 = 脚本顶部 `port`。

#### 发版验收跑法（进容器后）

```bash
# 改 blaslt_release_eval.sh 顶部配置区：
#   model_path  → 你的模型路径
#   port        → 服务实际端口
#   base_data_path → EvalScope 数据集根

# enable_thinking=false → 默认 BW 上大多数模型
bash blaslt_release_eval.sh

# enable_thinking=true → QWen3.x 推理模型
bash blaslt_release_eval.sh true

# 指定子集
bash blaslt_release_eval.sh false "humaneval,gpqa_diamond,math_vista"
```

#### EvalScope 关键命令（脚本内部）

```bash
evalscope eval \
    --model <model_path> \
    --api-url "http://<ip>:<port>/v1" \
    --api-key EMPTY \
    --eval-type openai_api \
    --eval-batch-size 64 \
    --datasets humaneval gpqa_diamond ... \
    --dataset-args '{"humaneval": {"dataset_id": "/das_dataset/eval_datas/humaneval", "review_timeout": 30}, ...}' \
    --generation-config '{"timeout":120000,"max_tokens":20480,"temperature":0,...}' \
    --stream --seed 42 --work-dir ./logdir
```

#### EvalScope 内置能力

- 自动从 SGLang `/server_info` 或 vLLM `/v1/models` 探测服务端容量，钳制 max_tokens 到 92%
- 相邻同配置数据集自动切段合并（减少 evalscope 进程开销）
- `--limit None|int|float` 支持全量/前N/前N%
- dataset_configs_json 给每个数据集塞 EvalScope 原生支持的 filters / subset_list 等

#### 不做

- 不 LD_LIBRARY_PATH 覆盖绕过
- 不修复 bug / 不 patch
- 不降低验收阈值 —— EvalScope 跑出来多少就是多少

#### 退出码

- `0`：所有数据集跑完且无 crash
- 非 `0`：有数据集 FAIL 或 evalscope 异常 → 镜像不满足发版要求

### step3_release_eval.py — 快速 smoke（DEPRECATED）

手动 sanity check 用，正式验收必走 EvalScope。
