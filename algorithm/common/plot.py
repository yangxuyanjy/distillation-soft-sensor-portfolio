# -*- coding: utf-8 -*-
"""
common/plot.py
通用绘图工具，被三个 train 脚本复用。
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体（避免图中乱码）
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_loss_curve(history: dict, title: str, save_path: str) -> None:
    """
    绘制训练/验证损失曲线。
    history: {"train_loss": [...], "val_loss": [...]}，每个 epoch 一项
    """
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    if not train_loss or not val_loss:
        return
    epochs = np.arange(1, len(train_loss) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, train_loss, label="训练损失", color="#1f77b4", linewidth=2)
    ax.plot(epochs, val_loss, label="验证损失", color="#d62728", linewidth=2)
    best_epoch = int(np.argmin(val_loss)) + 1
    best_val = val_loss[best_epoch - 1]
    ax.scatter(
        [best_epoch], [best_val], s=80, color="#d62728", zorder=5,
        label=f"最优 Val Loss = {best_val:.6f} @ Epoch {best_epoch}",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss 曲线已保存至 {save_path}")


def plot_pred_vs_true(
    trues_inv: np.ndarray,
    preds_inv: np.ndarray,
    title: str,
    save_path: str,
    max_points: int = 1000,
) -> None:
    """
    绘制验证集/测试集 真实 vs 预测 时序对比图。
    """
    n = len(trues_inv)
    if n == 0:
        return
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points).astype(int)
        trues_show, preds_show = trues_inv[idx], preds_inv[idx]
        note = f"（均匀抽样 {max_points}/{n}）"
    else:
        trues_show, preds_show = trues_inv, preds_inv
        note = f"（全部 {n}）"

    fig, ax = plt.subplots(figsize=(12, 5))
    x_axis = np.arange(len(trues_show))
    ax.plot(x_axis, trues_show, label="真实值", color="#1f77b4", linewidth=1.8)
    ax.plot(
        x_axis, preds_show, label="预测值", color="#d62728",
        linewidth=1.5, linestyle="--", alpha=0.85,
    )
    ax.set_xlabel("样本序号")
    ax.set_ylabel("AI10001B.PV")
    ax.set_title(f"{title} {note}")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"预测对比图已保存至 {save_path}")