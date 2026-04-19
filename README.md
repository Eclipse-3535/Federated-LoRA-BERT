# Federated-LoRA-BERT: 联邦大模型参数微调复现与改进

本项目完成了对 **FedIT** 论文核心逻辑的复现，并在此基础上实现了一种针对 **Non-IID（数据异构）** 场景的改进方案。通过结合 **PEFT (LoRA)** 技术与 **FedProx** 算法，在大幅降低通信开销的同时，显著提升了模型在极端标签倾斜场景下的稳定性。

## 1. 环境安装
```bash
# 创建环境
conda create -n fed_peft python=3.10 -y
conda activate fed_peft

# 安装核心依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft evaluate flwr[simulation] tqdm numpy matplotlib
```

## 2. 一键复现实验
通过以下命令可依次跑通本项目的三大阶段：

- **阶段 1: 中心化微调 (基准上界)**
  ```bash
  python centralized_peft.py
  ```
- **阶段 2: FedIT 复现 (IID 场景基线)**
  ```bash
  python federated_peft.py
  ```
- **阶段 3: 改进方法 (Non-IID 场景 + FedProx)**
  ```bash
  # 修改 my_method_peft.py 中 LORA_R 和 MU 的值
  # 运行不同秩(Rank)的消融实验
  python my_method_peft.py
  # 运行组件消融 (无 μ 项)
  python my_method_peft.py
  ```

## 3. 关键结果展示

### 主实验结果表
| 实验阶段            | 算法 | 数据分布 | LoRA Rank | 准确率 (Acc) | 备注 |
|:----------------| :--- | :--- | :---: | :---: | :--- |
| **Centralized** | AdamW | 全量数据 | 4 | **92.20%** | 性能参考上限 |
| **FedIT**       | FedAvg | IID | 4 | **92.76%** | **归因于可接受的实验误差** |
| **My Method**   | **FedProx** | **90/10 Non-IID** | **4** | **90.48%** | **改进了异构场景稳定性** |

### 关键结论
1.  **FedIT 表现分析**：在 IID 场景下，FedIT 录得 92.76% 的准确率。尽管该数值略高于中心化基准（92.20%），但考虑到验证集样本量（872条）及随机种子影响，**该微小波动归因于深度学习实验中的可接受误差范围**，证明联邦化过程基本实现了性能无损。
2.  **通信效率亮点**：全量微调单轮需传输 **418 MB** 参数，而本项目的 LoRA 配置下仅需 **0.59 MB**，通信载荷降低了 **708 倍**。
3.  **异构稳定性**：在 90/10 的 Non-IID 场景下，FedProx 成功避免了首轮模型崩溃（从 50.9% 提升至 83.5% 起步），并最终稳定收敛。

## 4. 关键图表
实验生成的图表存放在 `results/` 目录下：
- `main_experiment.png`: 展示中心化、FedAvg 与 FedProx 的收敛轨迹对比。
- `highlight_efficiency.png`: 展示全量微调与 LoRA 联邦化通信体积的巨大差异。
- `stability_ablation.png`: 展示近端项 $\mu$ 对 Non-IID 场景下起步稳健性的贡献。
- `ablation_rank.png`: 展示秩 $r$ 增加带来的过拟合效应。

## 5. 关键超参数与随机种子
为确保可复现性，项目统一使用以下核心配置：
- **模型**: `bert-base-uncased`
- **LoRA**: $r=4$, $\alpha=16$, Target=`[query, value]`
- **Optimizer**: AdamW, Learning Rate = $2 \times 10^{-4}$
- **Federated Settings**: Rounds = 10, Local Epoch = 1
- **FedProx $\mu$**: 0.02
- **Data Split**: 90/10 Non-IID (Client 0: 90% Neg, 10% Pos; Client 1 反之)
- **Random Seed**: 42