import json
import matplotlib.pyplot as plt
import numpy as np
import os


def load_json(path):
    with open(path, 'r') as f: return json.load(f)


# 主实验收敛曲线图
def plot_main_results():
    plt.figure(figsize=(9, 6))
    centralized = 0.9220
    fedavg = load_json("logs/fedavg_lora_results.json")
    mymethod = load_json("logs/my_method_results.json")

    rounds = fedavg["rounds"]
    plt.plot(rounds, fedavg["accuracy"], 'o-', label='FedIT (Baseline FedAvg)', color='#1f77b4', linewidth=2)
    plt.plot(rounds, mymethod["accuracy"], 's-', label='My Method (FedProx)', color='#2ca02c', linewidth=2)
    plt.axhline(y=centralized, color='r', linestyle='--', label=f'Centralized Upper Bound ({centralized:.4f})')

    plt.ylim(0.75, 0.95)
    plt.yticks(np.arange(0.75, 1.0, 0.05))

    plt.xlabel("Communication Rounds", fontsize=12)
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.title("Main Results: Accuracy Comparison (SST-2)", fontsize=14, fontweight='bold')

    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/main_experiment.png")
    plt.show()


# 亮点实验：通信效率分析
def plot_highlight():
    # BERT-base total: 110M params (418MB)
    # LoRA r=8: 0.3M params (1.2MB)
    labels = ['BERT Full Fine-tuning', 'LoRA Federated (r=4)']
    sizes = [418.00, 0.59]  # 单位 MB

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, sizes, color=['salmon', 'skyblue'])
    ax.set_yscale('log')  # 使用对数坐标
    ax.set_ylabel('Communication Size per Round (MB) - Log Scale')
    ax.set_title('Highlight: Communication Efficiency of PEFT')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height} MB', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    plt.savefig("results/highlight_efficiency.png")
    plt.show()


# 参数消融：LORA_R 对准确率的影响
def plot_ablation():
    r4 = load_json("logs/my_method_results_mu_0.02_lora_r_4.json")["accuracy"][-1]
    r8 = load_json("logs/my_method_results_mu_0.02_lora_r_8.json")["accuracy"][-1]
    r16 = load_json("logs/my_method_results_mu_0.02_lora_r_16.json")["accuracy"][-1]

    plt.figure(figsize=(7, 5))
    x = ['r=4', 'r=8', 'r=16']
    y = [r4, r8, r16]
    plt.bar(x, y, color='teal', alpha=0.7)
    plt.ylim(min(y) - 0.02, max(y) + 0.01)  # 聚焦差异
    plt.title("Ablation Study: Impact of LoRA Rank (r)")
    plt.ylabel("Final Round Accuracy")
    for i, v in enumerate(y):
        plt.text(i, v + 0.002, f"{v:.4f}", ha='center', fontweight='bold')

    plt.savefig("results/ablation_rank.png")
    plt.show()


# 消融实验：对比有无 MU 项对训练稳定性的影响
def plot_stability_ablation():
    plt.figure(figsize=(8, 5))

    no_mu = load_json("logs/my_method_results_mu_0_lora_r_4.json")
    plt.plot(no_mu["rounds"], no_mu["accuracy"], 'o--', label='W/O Proximal Term (mu=0)', color='red')

    with_mu = load_json("logs/my_method_results_mu_0.02_lora_r_4.json")
    plt.plot(with_mu["rounds"], with_mu["accuracy"], 's-', label='With Proximal Term (mu=0.02)', color='green')

    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy")
    plt.title("Ablation Study: Effectiveness of Proximal Term (Stability)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("results/stability_ablation.png")
    plt.show()


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    plot_main_results()
    plot_highlight()
    plot_ablation()
    plot_stability_ablation()