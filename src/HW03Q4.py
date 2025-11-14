import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# ---------------------------
# 通用工具函数
# ---------------------------
def plot_decision_boundary(clf, X, y, title="Decision boundary"):
    """绘制二分类模型的决策边界"""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    # 某些模型有 decision_function，有些只有 predict_proba
    if hasattr(clf, "decision_function"):
        Z = clf.decision_function(grid)
    else:
        Z = clf.predict_proba(grid)[:, 1]
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(5, 4))
    plt.contourf(xx, yy, Z, levels=30, cmap="RdBu", alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def add_label_noise(y, noise_rate=0.1, random_state=42):
    """在标签中随机翻转 noise_rate 比例的标签"""
    rng = np.random.RandomState(random_state)
    y_noisy = y.copy()
    n_samples = len(y)
    n_flip = int(noise_rate * n_samples)
    idx = rng.choice(n_samples, size=n_flip, replace=False)
    y_noisy[idx] = 1 - y_noisy[idx]  # 二分类 0/1 互换
    return y_noisy, idx


def evaluate_model(name, clf, X_train, y_train, X_test, y_test):
    """训练并评估一个模型，返回指标"""
    clf.fit(X_train, y_train)
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred_test, average="binary", zero_division=0
    )
    print(f"=== {name} ===")
    print(f"Train Acc: {acc_train:.3f}  Test Acc: {acc_test:.3f}")
    print(f"Precision: {p:.3f}  Recall: {r:.3f}  F1: {f1:.3f}\n")
    return acc_train, acc_test, p, r, f1


def main():
    # ---------------------------
    # 数据集：make_moons
    # ---------------------------
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # ============================================================
    # (1) RBF 核 SVM，并绘制分类边界
    # ============================================================
    rbf_svm = SVC(kernel="rbf", C=1.0, gamma=1.0, probability=True, random_state=42)
    print("Q4-1: RBF 核 SVM 性能：")
    evaluate_model("SVM-RBF (C=1, gamma=1)", rbf_svm, X_train, y_train, X_test, y_test)
    plot_decision_boundary(rbf_svm, X, y, title="Q4-1: SVM with RBF kernel")

    # ============================================================
    # (2) 调整 C 与 gamma，观察分类边界与性能变化
    # ============================================================
    print("Q4-2: 不同 C 与 gamma 对 RBF SVM 的影响：")
    Cs = [0.1, 1, 10]
    gammas = [0.1, 1, 5]

    plt.figure(figsize=(12, 10))
    for i, C in enumerate(Cs):
        for j, gamma in enumerate(gammas):
            clf = SVC(kernel="rbf", C=C, gamma=gamma, probability=True, random_state=42)
            clf.fit(X_train, y_train)
            y_pred_test = clf.predict(X_test)
            acc_test = accuracy_score(y_test, y_pred_test)

            x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
            y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
            xx, yy = np.meshgrid(
                np.linspace(x_min, x_max, 200),
                np.linspace(y_min, y_max, 200)
            )
            grid = np.c_[xx.ravel(), yy.ravel()]
            Z = clf.decision_function(grid).reshape(xx.shape)

            ax = plt.subplot(len(Cs), len(gammas), i * len(gammas) + j + 1)
            cs = ax.contourf(xx, yy, Z, levels=30, cmap="RdBu", alpha=0.6)
            ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k", s=10)
            ax.set_title(f"C={C}, gamma={gamma}\nTest Acc={acc_test:.2f}")
            ax.set_xticks([])
            ax.set_yticks([])

            print(f"  C={C}, gamma={gamma}, Test Acc={acc_test:.3f}")

    plt.suptitle("Q4-2: RBF SVM 不同 C 与 gamma 的决策边界", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # ============================================================
    # (3) 对比 RBF 核与线性核 SVM
    # ============================================================
    print("Q4-3: RBF 核 vs 线性核 SVM：")
    linear_svm = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    evaluate_model("SVM-linear (C=1)", linear_svm, X_train, y_train, X_test, y_test)

    plot_decision_boundary(linear_svm, X, y, title="Q4-3: SVM with linear kernel")
    # RBF 的边界已经在 Q4-1 中画过，可对比两张图

    # ============================================================
    # (4) 随机翻转 10% 标签，考察 SVM 对噪声的敏感性
    # ============================================================
    print("Q4-4: 加噪标签（10% 翻转）下 SVM-RBF 性能变化：")
    y_train_noisy, flip_idx = add_label_noise(y_train, noise_rate=0.1, random_state=0)
    print(f"  训练集中被翻转的样本数: {len(flip_idx)}")

    rbf_svm_clean = SVC(kernel="rbf", C=1.0, gamma=1.0, probability=True, random_state=42)
    rbf_svm_noisy = SVC(kernel="rbf", C=1.0, gamma=1.0, probability=True, random_state=42)

    print("  使用原始训练集：")
    evaluate_model("SVM-RBF (clean)", rbf_svm_clean, X_train, y_train, X_test, y_test)
    print("  使用加噪训练集：")
    evaluate_model("SVM-RBF (noisy)", rbf_svm_noisy, X_train, y_train_noisy, X_test, y_test)

    # 可视化加噪后决策边界
    rbf_svm_noisy.fit(X_train, y_train_noisy)
    plot_decision_boundary(
        rbf_svm_noisy, X, y,
        title="Q4-4: SVM-RBF decision boundary with noisy labels"
    )

    # ============================================================
    # (5) SVM / BP 神经网络 / C4.5 决策树 在原始&加噪数据集上训练和比较
    # ============================================================
    print("Q4-5: 三种模型在原始 / 加噪数据集上的性能比较：")

    # 三个模型的定义
    svm_model = SVC(kernel="rbf", C=1.0, gamma=1.0, probability=True, random_state=42)

    # BP 神经网络：多层感知机
    bp_model = MLPClassifier(
        hidden_layer_sizes=(20, 20),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=1000,
        random_state=42
    )

    # C4.5 决策树：用信息增益率近似，sklearn 用 criterion="entropy"（更接近 ID3/C4.5）
    c45_model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=None,
        random_state=42
    )

    models = {
        "SVM-RBF": svm_model,
        "BP-NN": bp_model,
        "C4.5-Tree": c45_model,
    }

    print("  使用原始训练集：")
    results_clean = {}
    for name, m in models.items():
        print(f"[CLEAN] {name}")
        results_clean[name] = evaluate_model(
            name, m, X_train, y_train, X_test, y_test
        )

    print("  使用加噪训练集：")
    results_noisy = {}
    for name, m in models.items():
        print(f"[NOISY] {name}")
        results_noisy[name] = evaluate_model(
            name, m, X_train, y_train_noisy, X_test, y_test
        )

    # 可视化三种模型在干净数据下的决策边界
    for name, m in models.items():
        m.fit(X_train, y_train)
        plot_decision_boundary(
            m, X, y,
            title=f"Q4-5: {name} on clean data"
        )

    # 在加噪数据下的决策边界
    for name, m in models.items():
        m.fit(X_train, y_train_noisy)
        plot_decision_boundary(
            m, X, y,
            title=f"Q4-5: {name} on noisy data"
        )

    # ============================================================
    # (6) 综合分析（这里用 print 给出要点，报告中可以整理成文字）
    # ============================================================
    print("Q4-6: 综合分析要点（可整理成报告文字）：")
    print("  - 对比 results_clean 与 results_noisy 可以看出：")
    print("    · SVM 在加入噪声后性能下降明显，因为少数噪声点很可能成为支持向量，强烈影响间隔。")
    print("    · BP 神经网络对噪声有一定鲁棒性，但学习率、正则等超参选择不当时也容易过拟合噪声。")
    print("    · C4.5 决策树在加噪后容易严重过拟合（深树会记住噪声样本），泛化性能下降更明显。")
    print("  - 非线性拟合能力上，RBF-SVM 与 BP 神经网络都可以形成复杂边界，线性 SVM 明显不足。")
    print("  - 泛化性能方面：在当前设置下，RBF-SVM 与 BP 往往优于单棵决策树；决策树可通过剪枝/集成改进。")
    print("  - 对噪声敏感度：SVM 和决策树较敏感，BP 取决于正则与训练轮数；可结合实验结果在报告中具体展开。")


if __name__ == "__main__":
    main()
