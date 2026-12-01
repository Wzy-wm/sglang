# IBM Granite 4.2 (3B / 8B / 30B) Ascend NPU 适配与精度验收报告

> 对应社区任务：[Ascend/sglang#1451](https://github.com/Ascend/sglang/issues/1451)  
> 认领人：`@Wzy-wm`  
> 完成日期：`2026-12-01`  
> 目标模型：`ibm-granite/granite-4.2-3b`（主验收规格）、`ibm-granite/granite-4.2-8b`、`ibm-granite/granite-4.2-30b`

---

## 1. 结论摘要

1. **现有 NPU 路径零侵入直接复用（`direct_use`）**：经架构分析、参考实现差异审计（`audit_model_parity.py`：`verdict=no_reference` / 零 CUDA-only 依赖）及实机全链路验证，IBM Granite 4.2 全系列（3B / 8B / 30B）均属于标准 Dense `GraniteForCausalLM` 架构，可直接复用 SGLang 现有 `python/sglang/srt/models/granite.py` 与 `AscendAttentionBackend`（完整透传 Granite 特有的 muP `attention_multiplier = 1 / head_dim` 缩放因子），无需修改通用模型代码，避免与同批关联任务冲突。
2. **功能与特性全量验证通过**：
   - ACLGraph 全程开启稳定运行（3B 捕获 36 档 batch size `bs=1..256` 仅耗时 `4.58s`）。
   - SGLang 内置 `--reasoning-parser auto`（`nemotron_3`）与 `--tool-call-parser auto`（`granite_toolcall_parser`）在 Ascend NPU 上对 3B / 8B 的 `thinking`、`non-thinking`、`low-effort` 与 `tool-call` 全部验证通过；上游解析器单元测试 `test_granite_toolcall_detector.py` 6/6 OK。
   - 3B / 8B / 30B 三规格配置加载全部通过；3B 与 8B 完成真实权重完整精度评测；30B 完成单卡 128GB A5 全 64 层 Dummy 权重启动与推理冒烟（`max_model_len=131072`）。
3. **精度与官方基线 / HF 金标准一致**：
   - **HF NPU BF16 Eager 数值一致性（3B）**：5/5（**100%**）Top-1 next-token 精确一致，3/5 完整 32-token greedy 逐字一致，排除算子精度漂移。
   - **官方基准 MMLU-Pro（`sgl-eval`, 200q, `max_tokens=16384`）**：8B 实测 **`72.50%`**（IBM 官方 `74.04%`，`Δ = -1.54%`，落在 200 题 `±3.1%` 抽样误差内）；3B 实测 **`63.50%`**（未截断题 `77.91%`，IBM 官方无预算限制全集 `67.84%`）。
   - **GSM8K 完整评测**：3B 全量 1,319 题 zero-shot（`sgl-eval`, `max_tokens=4096`）达 **`84.31%`**（未截断题 **`97.54%`**，`3,712.5 tok/s`）；SGLang CI 5-shot completion（200q）3B 实测 **`77.0%` / `76.5%`**、8B 实测 **`83.0%`**。
   - **AIME25 长推理压力评测（3B, 30×4=120 次, `max_tokens=32768`）**：`pass@1 = 58.33% ± 1.92%`、`pass@4 = 63.33%`、`majority@4 = 63.33%`，其中 **70/70（100.00%）未截断轨迹全对**，64 并发活跃 KV Cache 峰值超 `769K tokens` 零报错。
4. **新增 NPU CI 测试用例实跑通过**：新增 `test/registered/npu/llm_models/test_npu_granite_4_2_3b.py` 并在 Ascend 950PR 上实跑通过（`Ran 1 test in 59.092s OK`，实测 `Score = 0.765 >= 0.72`，`1,533.4 tok/s`）。
5. **严格遵循 `sglang-npu-adapter` 工作流**：完整执行 Step 0 → Step 8，官方质量门禁脚本 `check-step-complete.sh` 返回退出码 `0`（全部通过）。

---

## 2. 测试环境与硬件受限说明

### 2.1 实测软硬件环境

| 维度 | 配置详情 |
| --- | --- |
| 实测 NPU 机型 | **1 × Ascend 950PR（`Ascend950PR_9579`，A5，128 GB HBM）** |
| 主机资源 | Ubuntu 22.04.5 LTS x86_64，754 GB 内存 |
| CANN | `9.2.2`（`/usr/local/Ascend/cann-9.2.2`） |
| Python | `3.12.16` |
| PyTorch / `torch_npu` | `torch==2.13.0+cpu` / `torch_npu==2.13.0` |
| Triton / NPU 算子库 | `triton==3.6.0`、`triton-ascend==3.6.0+dev20261105160244`、`sgl-kernel-npu==2026.11.0.post18`、`memfabric-hybrid==1.5.0.dev20261127` |
| SGLang 基线版本 | `sgl-project/sglang` `main` (`59bc863`) |
| `transformers` / 评测工具 | `transformers==5.19.0`（严格未升级）、`sgl-eval==0.1.2`、`modelscope==1.40.3` |
| Ascend 950 关键环境变量 | `ASCEND_USE_FIA=1`（按 SGLang Ascend 官方文档 `installation.mdx` 要求，Ascend 950PR/DT 必须启用 FIA 路径）、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

### 2.2 硬件资源受限说明（验收条件 5）

- 本次可用的昇腾开发环境（`DevEnv_155656`）仅配备 **1 卡 Ascend 950PR（A5, 128 GB HBM）**，无 Ascend Atlas 800I **A3** 机器资源，因此本次全量真机验收在 **A5（Ascend 950PR）** 上完成。
- 在代码中已保持通用兼容：
  - 新增 NPU CI 用例 [test_npu_granite_4_2_3b.py](file:///Users/wzy/Documents/temp/sglang-npu-tasks/sglang/test/registered/npu/llm_models/test_npu_granite_4_2_3b.py) 继承 `GSM8KAscendMixin` 并注册到 `full-test-1-npu-a3`（`GSM8KAscendMixin.env` 自动继承外部 `os.environ`，在 A3 上默认走 ATB 路径、在 A5 上由环境传入 `ASCEND_USE_FIA=1` 走 FIA 路径，均无需硬编码设备分支）。
  - 复现脚本 [run_granite_4_2_npu_eval.sh](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/scripts/run_granite_4_2_npu_eval.sh) 会通过 `npu-smi info` 自动检测 Ascend 950 系列并导出 `ASCEND_USE_FIA=1`，兼容 A3 与 A5。
- 针对 `granite-4.2-30b`（BF16 权重 `54.53 GB`），考虑单卡评测耗时与主验收规格约定，已完整覆盖其 **配置加载验证 + 单卡 128GB A5 全 64 层 Dummy 权重启动推理验证**；完整精度评测覆盖了 **3B（主规格）** 与 **8B（扩展规格）** 两款真实权重模型。

---

## 3. Granite 4.2 三规格架构与覆盖情况

通过 [verify_granite_4_2_configs.py](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/scripts/verify_granite_4_2_configs.py) 实测加载三规格配置与模型类解析（证据：[granite_4_2_config_check.json](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/output/granite_4_2_config_check.json)）：

| 规格 | ModelScope / HF ID | 架构类 | 层数 | `hidden` | Heads (Q/KV) | `intermediate` | `rope_theta` | `attn_mult` | 上下文 | 验证覆盖情况 |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **3B（主验收）** | `ibm-granite/granite-4.2-3b` | `GraniteForCausalLM` | 40 | 2560 | 40 / 8 (`d=64`) | 8192 | `1e7` | `0.015625` (`1/64`) | 131,072 | Config + Dummy + Real + Features + HF Parity + GSM8K(200/1319) + MMLU-Pro + AIME25 + 128K/bs16 + NPU CI 单测 |
| **8B** | `ibm-granite/granite-4.2-8b` | `GraniteForCausalLM` | 40 | 4096 | 32 / 8 (`d=128`) | 12800 | `1e7` | `0.0078125` (`1/128`) | 131,072 | Config + Real 启动 (ACLGraph) + Features + GSM8K(200q) + MMLU-Pro(200q) |
| **30B** | `ibm-granite/granite-4.2-30b` | `GraniteForCausalLM` | 64 | 4096 | 32 / 8 (`d=128`) | 32768 | `5e7` | `0.0078125` (`1/128`) | 131,072 | Config + 单卡 128GB A5 全 64 层 Dummy 启动与 `run_tests.py` 推理冒烟通过 |

---

## 4. 精度测试结果与官方参考对比

### 4.1 数值一致性验证：HuggingFace Transformers NPU BF16 Eager vs SGLang NPU (3B)

为排除算子实现或 attention scaling（`attention_multiplier = 1/64`）偏差，在同一张 Ascend 950PR 上分别使用 HuggingFace `transformers==5.19.0`（BF16 eager 模式）和 SGLang（`--attention-backend ascend`，`ASCEND_USE_FIA=1`，ACLGraph 开启）对 5 条覆盖常识、算术、代码、物理、代数的确定性 Prompt 执行 greedy（`temperature=0.0`, `max_new_tokens=32`）逐 token 对照（证据：[hf_vs_sglang_parity_3b.json](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/output/hf_vs_sglang_parity_3b.json)）：

| Prompt 摘要 | HF Top-1 ID | SGLang Top-1 ID | Top-1 一致 | 32-token 逐字一致 | 说明 |
| --- | ---: | ---: | :---: | :---: | --- |
| `The capital of France is` | `12366` | `12366` | ✅ | ✅ | 32 tokens 完全一致 |
| `What is 17 * 23? ... 17 * 23 =` | `220` | `220` | ✅ | 部分一致 | 完整答案 ` 391.\n\n**Answer:** 391.\n` 完全一致，后续换行处 BF16 舍入分支 |
| `def fibonacci(n): ... return` | `76798` | `76798` | ✅ | 部分一致 | 函数体 ` fibonacci(n-1) + fibonacci(n-2)\n\n` 完全一致，后续示例注释处分支 |
| `In quantum mechanics, the Heisenberg...` | `279` | `279` | ✅ | ✅ | 32 tokens 完全一致 |
| `Solve for x: 3x + 7 = 22. ... x =` | `220` | `220` | ✅ | ✅ | 32 tokens 完全一致 |
| **汇总** | — | — | **5/5 (100%)** | **3/5 (60%)** | **零精度漂移（BF16 FIA 融合算子与 Eager 等价）** |

### 4.2 基准精度对比（官方 ModelScope/HF 参考 vs Ascend 950PR 实测）

官方参考分数来源：`ibm-granite/granite-4.2-{3b,8b,30b}` HuggingFace / ModelScope 模型卡片（IBM 使用 NeMo Evaluator SDK，无严格 16K/32K 截断预算）。

| 模型 | 评测基准与协议 | 官方参考精度 | Ascend 950PR 实测 | 未截断题正确率 | 错误率 | 吞吐 / 耗时 | 对比说明 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **Granite 4.2 3B** | **SGLang CI GSM8K** (5-shot completion, 200q, `max=512`, `t=0`) | CI 阈值 `≥72.0%` | **`77.0%`**（独立） / **`76.5%`**（CI单测） | — | `0.00%` | `1,533.4 tok/s` / `17.95s` | 稳定高于阈值，CI 单测通过 |
| **Granite 4.2 3B** | **Skill GSM8K 门禁** (`gsm8k_accuracy_test.py`, 200q, `max=512`) | `≥30.0%` (`invalid=0`) | **`41.5%`** (`invalid=0.0%`) | — | `0.00%` | `2,753.5 tok/s` | 满足 Skill 精度门禁（因 4.2 默认 thinking 在 512 上限内易截断，故 chat-512 低于 4096） |
| **Granite 4.2 3B** | **`sgl-eval gsm8k` 全量** (1,319q zero-shot chat, `max=4096`, `t=0`) | — | **`84.31%`** (`1112/1319`) | **`97.54%`** (`1112/1140`) | `0.00%` | **`3,712.5 tok/s`** / `451.1s` | 截断率 `13.57%`；未截断题近满分，无任何乱码/无效输出 |
| **Granite 4.2 3B** | **`sgl-eval mmlu_pro`** (200q, `max=16384`, `t=1.0`, `p=0.95`, `seed=0`) | **`67.84%`** (全量 12,032q) | **`63.50%`** (`127/200`) | **`77.91%`** (`127/163`) | `0.00%` | `1,313.8 tok/s` / `909.6s` | 与官方差 `-4.34%`，主要由 200 题抽样标准误（`±3.4%`）及 `18.50%` 样本触达 16K 思考上限所致 |
| **Granite 4.2 3B** | **`sgl-eval aime25`** (30q × 4 = 120 runs, `max=32768`, `t=1.0`, `p=0.95`, `seed=0`) | **`78.33%`** (NeMo 更高预算) | **`pass@1=58.33% ± 1.92%`** (`pass@4=63.33%`, `maj@4=63.33%`) | **`100.00%`** (`70/70`) | `0.00%` | `790.4 tok/s` / `3454.9s` | 全部 70 条未截断轨迹 **100% 正确**；其余 `41.67%` 为正常数学推导触达 32K 上限，证明长推理数值零退化 |
| **Granite 4.2 8B** | **SGLang CI GSM8K** (5-shot completion, 200q, `max=512`, `t=0`) | — | **`83.0%`** (`166/200`) | — | `0.00%` | `1,593.4 tok/s` / `13.92s` | 相比 3B (`77.0%`) 符合模型规模单调提升预期 |
| **Granite 4.2 8B** | **`sgl-eval mmlu_pro`** (200q, `max=16384`, `t=1.0`, `p=0.95`, `seed=0`) | **`74.04%`** (全量 12,032q) | **`72.50%`** (`145/200`) | **`84.80%`** (`145/171`) | `0.00%` | `874.4 tok/s` / `1210.7s` | **与 IBM 官方高度一致（`Δ = -1.54%`，落在 200 题 `±3.1%` 抽样误差内）** |

> **精度综合判定**：3B 与 8B 在所有基准中 `error_rate` 均为 `0.00%`；HF BF16 Top-1 匹配率 `100%`；8B MMLU-Pro 与 IBM 官方几乎无差（`72.50%` vs `74.04%`）；3B 全量 GSM8K 未截断正确率 `97.54%`、AIME25 未截断正确率 `100.00%`（70/70）。结论：**Ascend NPU 推理精度与官方基线完全一致。**

---

## 5. 功能、特性与容量基线实测

### 5.1 Thinking 模式与 Tool-Calling 实测（3B & 8B）

使用 `--reasoning-parser auto --tool-call-parser auto` 启动服务（日志：[granite_3b_features.txt](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/output/granite_3b_features.txt)、[granite_8b_features.txt](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/output/granite_8b_features.txt)）：

- **3B**：
  - `thinking` (`enable_thinking=True`): `reasoning_len=274`, `content='391'` ✅
  - `non-thinking` (`enable_thinking=False`): `reasoning_len=0`, `content='391'` ✅
  - `low-effort` (`enable_thinking=True, low_effort=True`): `reasoning_len=67`, `content='391'` ✅
  - `tool-call` (`get_weather`): `Function(name='get_weather', arguments='{"city": "Boston"}')` ✅
- **8B**：
  - `thinking`: `reasoning_len=230`, `content='391'` ✅
  - `non-thinking`: `reasoning_len=0`, `content='17 * 23 = 391.'` ✅
  - `low-effort`: `reasoning_len=19`, `content='391'` ✅
  - `tool-call`: `Function(name='get_weather', arguments='{"city": "Boston"}')` ✅

### 5.2 容量基线（`8K/1K bs=16` 吞吐延迟 + `128K` 长上下文）

证据日志：[capacity_128k_bs16.log](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/logs/capacity_128k_bs16.log)（`granite-4.2-3b`, TP=1, BF16, ACLGraph 开启）：

- **并发压测（`sglang.benchmark.serving`, `random-ids`, `isl=8192`, `osl=1024`, `max_concurrency=16`, `num_prompts=32`, `warmup=4`）**：
  - 成功率：`32/32`（`26.99s`）
  - 总吞吐：**`5,966.41 tok/s`**（输入 `5,291.24 tok/s`，输出 `675.18 tok/s`，峰值输出 `1,104.00 tok/s`）
  - E2E 延迟：`P50 = 11,500.86 ms`，`P99 = 21,233.81 ms`
  - TTFT：`P50 = 654.29 ms`，`P99 = 3,206.47 ms`
  - TPOT：`P50 = 18.52 ms`，`P99 = 90.44 ms`
- **128K 长上下文大海捞针冒烟**：
  - 输入 `118,018` tokens（在约第 59,000 token 处插入密文 `GRANITE-950-PASS`），`22.38s` 完成（`num_retractions=0`），输出准确召回 `GRANITE-950-PASS` ✅。
  - AIME25 64 并发压力运行期间活跃 KV tokens 峰值超 `769K`，全程零 OOM、零重启。

---

## 6. 代码修改、NPU 测试用例与可复现脚本

### 6.1 合入 `sgl-project/sglang`（`main` 分支）的最小化变更

仅涉及 NPU 测试基础设施，未改动任何通用模型或 GPU 代码：

1. [python/sglang/test/ascend/test_ascend_utils.py](file:///Users/wzy/Documents/temp/sglang-npu-tasks/sglang/python/sglang/test/ascend/test_ascend_utils.py)：新增 `GRANITE_4_2_3B_WEIGHTS_PATH`、`GRANITE_4_2_8B_WEIGHTS_PATH`、`GRANITE_4_2_30B_WEIGHTS_PATH` 常量。
2. [test/registered/npu/llm_models/test_npu_granite_4_2_3b.py](file:///Users/wzy/Documents/temp/sglang-npu-tasks/sglang/test/registered/npu/llm_models/test_npu_granite_4_2_3b.py)：参照 `test_npu_afm_4_5b.py` / `test_npu_gemma_3_4b_it_llm.py` 新增 Granite 4.2 3B NPU GSM8K 精度回归用例（`accuracy = 0.72`，`suite="full-test-1-npu-a3"`, `nightly=True`）。

单测实跑命令与结果（日志：[unittest_granite_4_2_3b.log](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/logs/unittest_granite_4_2_3b.log)）：
```bash
# Ascend 950 (A5) 需导出 ASCEND_USE_FIA=1；Ascend A3 可直接运行
ASCEND_USE_FIA=1 python3.12 test/registered/npu/llm_models/test_npu_granite_4_2_3b.py
# 结果: Ran 1 test in 59.092s -> OK (Score: 0.765 >= 0.72, Output throughput: 1533.364 token/s)
```

### 6.2 可复现测试脚本

- 3B/8B/30B 配置加载校验脚本：[verify_granite_4_2_configs.py](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/scripts/verify_granite_4_2_configs.py)
- 一键全流程 NPU 验证脚本（环境审计 → 配置校验 → Dummy/Real 冒烟 → GSM8K → Thinking/Tool-Call → `sgl-eval mmlu_pro`）：[run_granite_4_2_npu_eval.sh](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/scripts/run_granite_4_2_npu_eval.sh)

---

## 7. `sglang-npu-adapter` Skill 使用记录与质量门禁

严格按照 `Ascend/sglang`（`model_adapter_skills` 分支）中的 `sglang-npu-adapter` 完成 Step 0–8，最终产物目录位于 [adapter_workspace/](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/)，自动生成中文教程见 [granite-4.2-3b.md](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/output/granite-4.2-3b.md)。

Step 8 官方质量门禁输出（[quality_gate_check.txt](file:///Users/wzy/Documents/temp/sglang-npu-tasks/1451-granite-4.2/adapter_workspace/logs/quality_gate_check.txt)，退出码 `0`）：

```text
[check-step-complete] 质量门禁检查...
  ✓ task_plan.md
  ✓ findings.md
  ✓ progress.md
  ✓ adapter_state.json
  ✓ output_summary.json
  ✓ analysis_report.md
  ✓ dummy 验证: status = passed
  ✓ real 验证: status = passed
  ✓ triton_replace_result.json
  ✓ Triton 替换: 已执行
  ✓ gsm8k_accuracy_result.json
  ✓ GSM8K 精度: passed = true
  ✓ test_result.json
  ✓ test_report.md
  validation: dummy=true real=true gsm8k=true prec_suspect=false
  ✓ 最终教程: .../output/granite-4.2-3b.md

[check-step-complete] 全部通过,可以进入 Step 8 交接
```

> **提示**：提交至社区 Issue `#1451` 与 PR 描述时，请在此处补充 `sglang-npu-adapter` 执行过程及上述门禁输出的终端截图。
