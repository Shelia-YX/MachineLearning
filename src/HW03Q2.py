import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, init_method="xavier"):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.init_method = init_method
        self.initialize_parameters()

    # =========================
    # 权重初始化
    # =========================
    def initialize_parameters(self):
        if self.init_method == 'normal':
            self.W1 = np.random.randn(self.input_size, self.hidden_size)
            self.b1 = np.zeros((1, self.hidden_size))
            self.W2 = np.random.randn(self.hidden_size, self.output_size)
            self.b2 = np.zeros((1, self.output_size))

        elif self.init_method == 'xavier':
            limit1 = np.sqrt(6 / (self.input_size + self.hidden_size))
            limit2 = np.sqrt(6 / (self.hidden_size + self.output_size))
            self.W1 = np.random.uniform(-limit1, limit1, (self.input_size, self.hidden_size))
            self.b1 = np.zeros((1, self.hidden_size))
            self.W2 = np.random.uniform(-limit2, limit2, (self.hidden_size, self.output_size))
            self.b2 = np.zeros((1, self.output_size))

        elif self.init_method == 'he':
            self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2 / self.input_size)
            self.b1 = np.zeros((1, self.hidden_size))
            self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(2 / self.hidden_size)
            self.b2 = np.zeros((1, self.output_size))

        else:
            raise ValueError("Unsupported initialization method")

    # ==============
    # 激活函数
    # ==============
    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    # =========================
    # 前向传播
    # =========================
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.h = self.relu(self.z1)
        self.z2 = self.h @ self.W2 + self.b2
        self.y_pred = self.sigmoid(self.z2)
        return self.y_pred

    # =========================
    # 反向传播
    # =========================
    def backward(self, X, y, y_pred):
        m = X.shape[0]

        # 输出层梯度
        dz2 = (y_pred - y.reshape(-1, 1))

        # 隐藏层梯度
        dz1 = (dz2 @ self.W2.T) * self.relu_deriv(self.z1)

        # 计算梯度
        self.dW2 = (self.h.T @ dz2) / m
        self.db2 = np.sum(dz2, axis=0, keepdims=True) / m
        self.dW1 = (X.T @ dz1) / m
        self.db1 = np.sum(dz1, axis=0, keepdims=True) / m

    # =========================
    # Mini-batch SGD 训练
    # =========================
    def train(self, X, y, learning_rate, epochs, batch_size):
        losses = []
        accuracies = []
        m = X.shape[0]

        for epoch in range(epochs):
            # 打乱
            idx = np.random.permutation(m)
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                y_pred = self.forward(X_batch)
                self.backward(X_batch, y_batch, y_pred)

                # 参数更新
                self.W1 -= learning_rate * self.dW1
                self.b1 -= learning_rate * self.db1
                self.W2 -= learning_rate * self.dW2
                self.b2 -= learning_rate * self.db2

            # 记录损失和准确率
            y_pred_all = self.forward(X)
            loss = -np.mean(y * np.log(y_pred_all + 1e-8) +
                            (1-y) * np.log(1 - y_pred_all + 1e-8))
            preds = (y_pred_all > 0.5).astype(int)
            acc = accuracy_score(y, preds)

            losses.append(loss)
            accuracies.append(acc)

            print(f"Epoch {epoch+1}/{epochs}  Loss={loss:.4f}  Acc={acc:.4f}")

        return losses, accuracies


# =========================
# 绘制决策边界
# =========================
def plot_decision_boundary(model, X, y):
    x_min, x_max = X[:, 0].min()-0.5, X[:, 0].max()+0.5
    y_min, y_max = X[:, 1].min()-0.5, X[:, 1].max()+0.5

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.forward(grid)
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, levels=30, cmap="RdBu", alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k")
    plt.title("Decision Boundary")
    plt.show()


# =========================
# 绘制训练曲线
# =========================
def plot_training_process(losses, accuracies):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses)
    plt.title("Loss Curve")
    plt.xlabel("Epoch")

    plt.subplot(1, 2, 2)
    plt.plot(accuracies)
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.show()


# =========================
# 主函数
# =========================
def main():
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
    y = y.reshape(-1, 1)

    model = NeuralNetwork(2, 8, 1, init_method="he")
    losses, accuracies = model.train(
        X, y, learning_rate=0.05, epochs=200, batch_size=32
    )

    plot_training_process(losses, accuracies)
    plot_decision_boundary(model, X, y)


if __name__ == "__main__":
    main()
