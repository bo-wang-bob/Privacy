# GGEUR 的 BERT Adapter 迁移实现

本文件说明 Ma 等《Geometric Knowledge-Guided Localized Global Distribution
Alignment for Federated Learning》(CVPR 2025) 在仓库 BERT Adapter/CoLA 协议中的
实现。实现为 `defense.name: ggeur`，保留现有 BERT Adapter、FedSGD 和成员推理
审计链路。

## 为什么不在最终 embedding 上生成

论文的 GGEUR 在冻结 CLIP 编码器的最终 embedding 上按类生成新 embedding，随后
仅训练本地 MLP。仓库当前 BERT 线训练的是 BERT Adapter（位于 Transformer
各层）和分类头，若只在最终 [CLS]/pooler 特征上生成，就无法继续训练 Adapter。
因此本实现把几何空间移到 **冻结 BERT 的 word embedding 层**：

- 原始 token 的 `word_embeddings(input_ids)` 作为几何表示；
- 每个样本按固定的实际最大序列长度对齐到 `L`（CoLA 为 47），仅统计内容 token；
  `[CLS]`、最后一个有效 token `[SEP]` 和 padding 被掩码；
- 生成后的 word embeddings 通过 `backbone(inputs_embeds=...)` 送入标准 BERT；
  位置 embedding、token type、LayerNorm、dropout 仍由原 BERT 处理；
- Adapter 和分类头保持原有可训练范围，攻击仍观察原来的上传梯度。

## 方法

1. 每个客户端在训练前对本地完整训练集计算逐类样本数、均值和协方差因子；
2. 服务器按论文 Eq.(4) 聚合全局协方差，包含类内协方差和客户端均值差：

   \[
   \Sigma_c = \sum_k \frac{n_{k,c}}{N_c}
   \left[\Sigma_{k,c} +
   (\mu_{k,c}-\mu_c)(\mu_{k,c}-\mu_c)^T\right]
   \]

3. 对每个类别做截断特征分解，保留 top-k 特征向量/特征值；
4. 每个原始样本按 Eq.(5) 生成新的 word embedding：

   \[
   h'_{i,v} = h_i + \sum_{j=1}^{k}\epsilon_{j}
   \lambda_{c,j}^{p}u_{c,j}
   \]

   默认 `p=0.5`（仓库现有的协方差语义），可配置为 `1.0`（论文式(5)的字面写法）；
5. 默认保留原 batch 并额外训练 1 个生成视图。每个客户端每轮仍只执行一次
   optimizer step，只上传 Adapter/分类头梯度；原始 batch 成员定义不变。

## 配置

```yaml
defense:
  name: ggeur
  ggeur:
    rank: 32
    views_per_record: 1
    eigenvalue_power: 0.5
    replacement_policy: augment
    max_length: 128
```

`replacement_policy=replace` 时只训练生成视图；`augment` 时原视图与生成视图
CE 平均。`max_length` 是统计允许的上限，实际 `L` 由完整训练集的最大有效
token 长度确定。

运行入口：

```bash
python3 scripts/run_fedllm_adapter.py \
  --config configs/_ggeur500_bert_cola.yaml

python3 scripts/run_fedllm_adapter.py \
  --config configs/_ggeur1500_bert_cola.yaml
```

结果目录仍为：

```text
results/<时间>_bert_adapter_cola_fedsgd_ggeur_seed42_target0/
```

重点文件：`privacy_audit/summary.json`、`training_metrics.csv`、
`run_config.yaml`、`defense_summary.json`、`ggeur/` 和 `logs/`。

## 几何产物

`<结果目录>/ggeur/` 保存：

- `client_*_stats.pt`：逐类 count、mean、covariance factor；
- `global_geometry.pt`：逐类全局均值、特征值、特征向量和聚合元数据；
- `client_*_receipt.json`：下发回执与全局几何 SHA256；
- `statistics_manifest.json`：本地统计文件校验值和类计数；
- `summary.json`：本次训练使用的几何/生成配置和运行摘要。

CoLA 当前实际最大有效长度为 47，几何维度为 `47 × 768 = 36,096`。默认
top-32 的方差覆盖约为 class 0: 0.2966、class 1: 0.2858；这是对论文全维
最终 embedding 生成的截断近似。

## 与论文的明确差异

- 几何空间是 BERT 输入 word embedding，不是 CLIP 最终 embedding；
- 局部端模型是 trainable BERT Adapter + 分类头，不是 MLP；
- 全局协方差使用 top-k 截断，而不是全维；
- 为保证 FedSGD 单 batch 协议，生成在原 batch 上在线进行，默认每条原始记录
  一个生成视图，不构造论文里的 2000/500 级离线增广集合；
- 类别统计没有 DP 保护，现有 7/11 种攻击也不审计统计上传。

## 扩展：全局均值混合与风险控制

`ggeur` 新增以下可选配置，默认值保持旧的 `source/fixed` 行为：

```yaml
ggeur:
  center_source: source        # source | global_class
  mixing_mode: fixed           # fixed | risk
  center_mix: 0.0              # fixed 模式下的 r
  risk_tail_fraction: 1.0
  risk_score: signed_loss_gap  # signed_loss_gap | absolute_loss_gap
  risk_scale: 1.0              # risk 权重整体缩放
```

`center_source: global_class` 时，生成中心为
`(1-r) h + r mu_global_class`；`mixing_mode: fixed` 使用固定 `center_mix`，
`mixing_mode: risk` 通过上一轮 own/other 损失差得到逐样本风险权重。
第一轮没有参考状态时风险为 0，仍使用原始局部中心；`risk_scale` 在 risk 模式
下整体缩放风险权重（本轮 500 轮完整风险混合使用 1.0，轻量对照使用 0.25）。

## 扩展：GGEUR + CoFedMID 上传保护

`ggeur_cofed` 在 GGEUR 训练后调用 CoFedMID 的上传扰动：

- `cofedmid_partition: false`、`cofedmid_compensation: false`；
- 只启用 `cofedmid_perturbation: true`，在单客户端上传梯度上加参数尾部噪声；
- 不使用 CoFedMID 的动态类别分配、EXP3 回收和验证集补偿。

```bash
python3 scripts/run_fedllm_adapter.py \
  --config configs/_ggeur_cofed_500_bert_cola.yaml
```

该组合的重点是观察 ProjRes 等依赖上传子空间的攻击，不能把它描述成完整
CoFedMID 复现。

## 验证

已运行：

```bash
python3 -m pytest -q tests/test_ggeur_adapter.py
python3 -m pytest -q tests/test_ggeur_adapter.py \
  tests/test_cofedmid.py tests/test_risk_synthesis.py \
  tests/test_gpt2_adapter_schedule.py
python3 scripts/run_fedllm_adapter.py \
  --config configs/_ggeur500_bert_cola.yaml \
  --rounds 2 --attacks blackbox_loss --results-dir /tmp/ggeur_smoke
```

2 轮 smoke 完成了 30 客户端几何初始化、原视图＋生成视图训练、证书/摘要写入和
成员推理攻击读取。

## 500 轮结果（seed=42，target=0，7 种 exact-batch 攻击）

结果目录：
`results/2026-12-23_05-34-53-916027_bert_adapter_cola_fedsgd_ggeur_seed42_target0/`

最终训练指标：

| 配置 | Accuracy | MCC | Loss |
| --- | ---: | ---: | ---: |
| GGEUR 500 | 78.43% | 0.4563 | 0.4748 |
| 无防御 500 | 79.10% | 0.4814 | 0.4659 |

攻击 AUC（越低越好）：

| Attack | GGEUR 500 | 无防御 500 |
| --- | ---: | ---: |
| blackbox_loss | 0.4887 | 0.4941 |
| grad_cosine | 0.6355 | 0.6363 |
| gradient_diff | 0.6996 | 0.6738 |
| score_diff | 0.5996 | 0.5887 |
| score_ratio | 0.5574 | 0.4852 |
| fedmia_cosine | 0.6570 | 0.6238 |
| projres | 1.0000 | 1.0000 |

当前配置下，GGEUR 的 utility 接近无防御但略低；7 种攻击中 2 种 AUC 略降、
4 种升高、ProjRes 均为 1.0，未显示稳定的隐私收益。该结论仅对应单 seed、
500 轮、rank=32、augment 的配置，不外推到 `replace` 或更高 rank。

## 1500 轮结果（seed=42，target=0，7 种 exact-batch 攻击）

结果目录：
`results/2026-12-23_05-54-24-724354_bert_adapter_cola_fedsgd_ggeur_seed42_target0/`

最终训练指标：

| 配置 | Accuracy | MCC | Loss |
| --- | ---: | ---: | ---: |
| GGEUR 1500 | 81.40% | 0.5500 | 0.4223 |
| 无防御 1500 | 81.02% | 0.5530 | — |
| CoFedMID 1500 | 81.26% | 0.5453 | — |

攻击 AUC / TPR@1%FPR：

| Attack | GGEUR AUC | GGEUR TPR@1% | 无防御 AUC | 无防御 TPR@1% | CoFedMID AUC | CoFedMID TPR@1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blackbox_loss | 0.5633 | 0.0000 | 0.5711 | 0.0000 | 0.5016 | 0.0000 |
| grad_cosine | 0.7168 | 0.3125 | 0.7949 | 0.4375 | 0.5164 | 0.0625 |
| gradient_diff | 0.4668 | 0.0000 | 0.4531 | 0.0000 | 0.4789 | 0.0000 |
| score_diff | 0.5215 | 0.0000 | 0.5402 | 0.0000 | 0.5164 | 0.0000 |
| score_ratio | 0.5918 | 0.0625 | 0.6367 | 0.1250 | 0.5172 | 0.0000 |
| fedmia_cosine | 0.7941 | 0.5625 | 0.7937 | 0.3750 | 0.4941 | 0.0625 |
| projres | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7984 | 0.1875 |

1500 轮时 GGEUR 的 utility 基本追平无防御；相对无防御，排除 ProjRes 后
blackbox_loss、grad_cosine、score_diff、score_ratio 的 AUC 有下降，
gradient_diff 略升，fedmia_cosine 基本持平但 TPR@1% 反而更高；ProjRes
仍为 1.0。整体不是稳定的强隐私防御，效果弱于同一训练协议下的 CoFedMID。
该结论仍只对应单 seed、rank=32、augment 配置。

## 方案 1：replace + 2 views（500 轮）

结果目录：
`results/2026-12-24_01-38-02-758685_bert_adapter_cola_fedsgd_ggeur_seed42_target0/`

最终 Accuracy 78.04%、MCC 0.4439、loss 0.4836。非 ProjRes 的 6 种攻击
平均 AUC 为 **0.6314**（augment 500 为 0.6063，无防御 500 为 0.5837），
ProjRes AUC 为 1.0000。该配置在 500 轮没有显示隐私收益，且 utility 略降。

## 方案 3：全局均值 + risk mixing（500 轮，risk_scale=1.0）

结果目录：
`results/2026-12-24_01-58-59-390962_bert_adapter_cola_fedsgd_ggeur_seed42_target0/`

最终 Accuracy 69.42%、MCC 0.0762、loss 0.6007，基本退化到多数类预测。
攻击 AUC 为 blackbox 0.4699、grad_cosine 0.5770、gradient_diff 0.6215、
score_diff 0.5348、score_ratio 0.5840、fedmia_cosine 0.5625、
ProjRes 0.8465。虽然 AUC/TPR 较低，但主要是模型效用崩溃造成的，
当前强度的中心混合不能作为可用优化。下一组用 `risk_scale=0.25` 降低混合幅度。

轻量对照（`risk_scale=0.25`，500 轮）结果目录：
`results/2026-12-24_02-51-31-484919_bert_adapter_cola_fedsgd_ggeur_seed42_target0/`

最终 Accuracy 76.99%、MCC 0.4130、loss 0.5010；非 ProjRes 平均 AUC 升至
**0.6808**，ProjRes 1.0000，6 种非 ProjRes 攻击平均 TPR@1% 约 0.1875。
轻量混合没有恢复可接受的隐私效果，且 utility 仍低于方案 1，因此当前
token 空间中心混合（固定或风险）在这组设置下不建议继续。

## 方案 4：GGEUR（replace+2 views）+ CoFedMID 上传扰动（500 轮）

结果目录：
`results/2026-12-24_02-30-07-958019_bert_adapter_cola_fedsgd_ggeur_cofed_seed42_target0/`

最终 Accuracy 78.04%、MCC 0.4439、loss 0.4836，与方案 1 的 GGEUR 基础配置
完全相同。攻击 AUC：blackbox 0.4813、grad_cosine 0.4996、
gradient_diff 0.6789、score_diff 0.5070、score_ratio 0.5227、
fedmia_cosine 0.5176、ProjRes 0.6602；7 种攻击的 TPR@1% 均为 0。

相对方案 1，非 ProjRes 平均 AUC 从 0.6314 降到 0.5345，ProjRes 从 1.0000
降到 0.6602，utility 不变。这个结果说明上传扰动对 ProjRes/梯度类攻击
有效，是目前三组中较有希望的组合；但仍只有单 seed、500 轮，且不是完整
CoFedMID（其类别分配、EXP3 回收和验证集补偿未启用）。

## Contextual CLS experiments

Use the standard runner with configs/ggeur/cls12_replace_500.yaml.
The top-level cls_depth defaults to 0 (original token path). With 1, BERT
is frozen and one residual adapter acts on the final CLS vector. With 12,
eleven adapters transform full sequences and the last adapter acts on CLS
before the frozen pooler. The original records determine labels and source
features even in replace mode. Only generated views contribute to its loss.
Class geometry is estimated once before training. In the 12-layer setup the
representation can drift. Each seed can be selected with --seed 42 or --seed 43.

The plain and ggeur files provide paired baselines. ProjRes reads
final_adapter.down.weight. The current audit caps rank by source batch size,
which can underestimate rank for multiple views. Treat those results as
exploratory. Check the actual perturbation mask in defense_summary.json for
combined runs because the audit flag may disagree. These runs provide no DP guarantee.
