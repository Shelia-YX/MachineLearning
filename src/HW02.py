import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, classification_report)
import matplotlib.pyplot as plt
from collections import Counter
rng = np.random.default_rng(42)

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from scipy.stats import ttest_rel
from math import comb

from sklearn.pipeline import make_pipeline

def _augment_with_ones(X: np.ndarray) -> np.ndarray:
    """在特征矩阵最后一列拼接常数 1，用于学习截距项"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    ones = np.ones((X.shape[0], 1), dtype=float)
    Z = np.hstack([X, ones])  # 形状: (n, d+1)
    return Z

def linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    '''
    线性回归闭式解（含截距）
    参数:
      X_train: (n, d) 训练样本
      y_train: (n,) 或 (n,1) 每个样本标签
    返回:
      w: (d+1, 1) 权重矩阵，最后一维对应截距 b
    '''
    Z = _augment_with_ones(X_train)              # (n, d+1)
    y = np.asarray(y_train, dtype=float).reshape(-1, 1)  # (n, 1)

    # 正常的法方程解： w = (Z^T Z)^{-1} Z^T y
    # 为了数值稳定，使用伪逆：w = pinv(Z) y
    w = np.linalg.pinv(Z) @ y                    # (d+1, 1)
    return w.ravel()

def _predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    '''给定权重（含截距）做预测，返回形状 (n,)'''
    Z = _augment_with_ones(X)                    # (n, d+1)
    y_hat = (Z @ w).reshape(-1)                  # 展平成 (n,)
    return y_hat

def MSE(X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray,  y_test: np.ndarray) -> float:
    '''
    调用 linear_regression 得到权重并在测试集上计算 MSE
    参数:
      X_train: (n, d) 训练样本
      y_train: (n,) 或 (n,1) 训练标签
      X_test : (m, d) 测试样本
      y_test : (m,) 或 (m,1) 测试标签
    返回:
      标量 MSE
    '''
    w = linear_regression(X_train, y_train)
    y_pred = _predict(X_test, w)
    y_true = np.asarray(y_test, dtype=float).reshape(-1)
    mse = np.mean((y_true - y_pred) ** 2)
    return float(mse)

def NO1():
    arr = np.genfromtxt("../data/boston.csv", delimiter=",", skip_header=1)
    X = arr[:, :-1]
    y = arr[:, -1]
    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.33, random_state=42)
    w = linear_regression(train_X, train_y)
    linear_regression_MSE = MSE(train_X, train_y, test_X, test_y)
    print("w:", w)
    print("mse:", linear_regression_MSE)

def evaluate(model, X_te, y_te, name):
    prob = model.predict_proba(X_te)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_te)
    prob = np.asarray(prob).ravel()
    y_te = np.asarray(y_te).ravel().astype(int)

    pred = (prob >= 0.5).astype(int)
    P = precision_score(y_te, pred, zero_division=0)
    R = recall_score(y_te, pred, zero_division=0)
    F1 = f1_score(y_te, pred, zero_division=0)
    AUC = float(roc_auc_score(y_te, prob))
    print(f"\n==={name}===")
    print(classification_report(y_te,pred,digits=4,zero_division=0))
    print(f"Precision={P:4f} Recall={R:4f} F1={F1:4f} AUC={AUC:4f}")
    fpr,tpr,thr = roc_curve(y_te,prob)
    return fpr,tpr,AUC

def NO2_1():
    df = pd.read_csv("../data/creditcard.csv")
    X = df.drop(columns=["Class"]).values.astype(float)
    y = df["Class"].values.astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    lr = LogisticRegression(max_iter=2000, class_weight=None, n_jobs=None)
    dt = DecisionTreeClassifier(random_state=42)

    lr.fit(X_tr, y_tr)
    dt.fit(X_tr, y_tr)
    fpr_lr, tpr_lr, auc_lr = evaluate(lr, X_te, y_te, "Logistic Regression")
    fpr_dt, tpr_dt, auc_dt = evaluate(dt, X_te, y_te, "Decision Tree")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr_lr, tpr_lr, label=f"LR (AUC={auc_lr:.3f})")
    plt.plot(fpr_dt, tpr_dt, label=f"DT (AUC={auc_dt:.3f})")
    plt.plot([0, 1], [0, 1], "--", alpha=0.5)
    plt.xlabel("False Positive Rate");
    plt.ylabel("True Positive Rate");
    plt.title("ROC on Test")
    plt.legend();
    plt.tight_layout();
    plt.show()

def make_ratio_subset(X, y, ratio_neg_pos, random_state=42):
    rs = np.random.RandomState(random_state)
    pos_idx = np.where(y==1)[0]
    neg_idx = np.where(y==0)[0]
    n_pos = len(pos_idx)
    target_neg = min(len(neg_idx), int(ratio_neg_pos * n_pos))
    keep_neg = rs.choice(neg_idx, size=target_neg, replace=False)
    keep = np.concatenate([pos_idx, keep_neg])
    rs.shuffle(keep)
    return X[keep], y[keep]

def compare_ratios(X_tr, y_tr, X_te, y_te, ratios=(10,100,200)):
    results = []
    print("\n=== 训练集原始分布 ===", Counter(y_tr))
    for r in ratios:
        Xr, yr = make_ratio_subset(X_tr, y_tr, r, random_state=42)
        print(f"\n--- 训练比例 负:正 = {r}:1, 规模={len(yr)}, 分布={Counter(yr)}")
        lr = LogisticRegression(max_iter=2000)
        dt = DecisionTreeClassifier(random_state=42)
        lr.fit(Xr, yr); dt.fit(Xr, yr)
        def metrics(model):
            prob = model.predict_proba(X_te)[:,1]
            pred = (prob>=0.5).astype(int)
            return (precision_score(y_te, pred, zero_division=0),
                    recall_score(y_te, pred, zero_division=0),
                    f1_score(y_te, pred, zero_division=0),
                    roc_auc_score(y_te, prob))
        results.append(("LR", r, *metrics(lr)))
        results.append(("DT", r, *metrics(dt)))
    cols = ["Model", "Neg:Pos", "Precision", "Recall", "F1", "AUC"]
    return pd.DataFrame(results, columns=cols)

def NO2_2():
    df = pd.read_csv("../data/creditcard.csv")
    X = df.drop(columns=["Class"]).values.astype(float)
    y = df["Class"].values.astype(int)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    tbl = compare_ratios(X_tr, y_tr, X_te, y_te)
    print(tbl)

def NO4_2():
    X, y = load_breast_cancer(return_X_y=True)  # UCI breast cancer (sklearn 自带)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    depths = [1, 2, 3, 4, 5, 8, 12, None]  # None=不限制
    print(f"{'depth':>6}  {'train_acc':>9}  {'test_acc':>8}  {'leafs':>5}  {'nodes':>5}")
    for md in depths:
        clf = DecisionTreeClassifier(max_depth=md, random_state=42)
        clf.fit(Xtr, ytr)
        tr = accuracy_score(ytr, clf.predict(Xtr))
        te = accuracy_score(yte, clf.predict(Xte))
        print(f"{str(md):>6}  {tr:9.3f}  {te:8.3f}  {clf.get_n_leaves():5d}  {clf.tree_.node_count:5d}")

# 数据
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

def acc(model):
    return accuracy_score(yte, model.predict(Xte))

def mcnemar_p(y_true, y_hat1, y_hat2):
    # 2x2: [both correct, 1 correct; 2 correct, both wrong]，我们只需 b01,b10
    b01 = np.sum((y_hat1 == y_true) & (y_hat2 != y_true))
    b10 = np.sum((y_hat1 != y_true) & (y_hat2 == y_true))
    # 精确二项检验（双侧）
    n = b01 + b10
    k = min(b01, b10)
    # p = 2 * sum_{i=0..k} C(n,i)/2^n
    p = 2 * sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n) if n > 0 else 1.0
    return p, b01, b10

def cv_scores(model):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    out = []
    for tr, va in skf.split(X, y):
        m = DecisionTreeClassifier(**model.get_params())
        m.fit(X[tr], y[tr])
        out.append(accuracy_score(y[va], m.predict(X[va])))
    return np.array(out)

def NO4_3():
    # 1) 未剪枝
    unpruned = DecisionTreeClassifier(random_state=42)
    unpruned.fit(Xtr, ytr)

    # 2) 预剪枝（给一组合理的约束；也可网格搜索后挑一组）
    prepruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
    prepruned.fit(Xtr, ytr)

    # 3) 后剪枝（沿 ccp_alpha 路径选测试集最优；也可用交叉验证选）
    path = DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(Xtr, ytr)
    alphas = path.ccp_alphas
    best_te_acc, best_post = -1, None
    for a in alphas:
        m = DecisionTreeClassifier(random_state=42, ccp_alpha=a)
        m.fit(Xtr, ytr)
        te = accuracy_score(yte, m.predict(Xte))
        if te > best_te_acc:
            best_te_acc, best_post = te, m
    print("Unpruned  test acc:", acc(unpruned))
    print("Prepruned test acc:", acc(prepruned))
    print("Postpruned test acc:", acc(best_post))
    for name, other in [("Pre", prepruned), ("Post", best_post)]:
        p, b01, b10 = mcnemar_p(yte, unpruned.predict(Xte), other.predict(Xte))
        print(f"McNemar(Unpruned vs {name}) p={p:.4g}  b01={b01}, b10={b10}")
    u_scores = cv_scores(unpruned)
    p_scores = cv_scores(prepruned)
    o_scores = cv_scores(best_post)

    print("5-fold mean acc: unpruned", u_scores.mean(), "pre", p_scores.mean(), "post", o_scores.mean())
    print("t-test unpruned vs pre:", ttest_rel(u_scores, p_scores))
    print("t-test unpruned vs post:", ttest_rel(u_scores, o_scores))

def NO4_4():
    print("== LogisticRegression (C: 大→弱正则) ==")
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for it in [200, 500, 1000]:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=it, n_jobs=1))
            pipe.fit(Xtr, ytr)
            tr = accuracy_score(ytr, pipe.predict(Xtr))
            te = accuracy_score(yte, pipe.predict(Xte))
            print(f"C={C:<6} iter={it:<4}  train={tr:.3f}  test={te:.3f}")

    print("\n== SGDClassifier (alpha: 小→弱正则) ==")
    for alpha in [1e-1, 1e-2, 1e-3, 1e-4]:
        for it in [3, 10, 50, 200]:
            pipe = make_pipeline(StandardScaler(),
                                 SGDClassifier(loss='log_loss', alpha=alpha, max_iter=it, tol=None, random_state=42))
            pipe.fit(Xtr, ytr)
            tr = accuracy_score(ytr, pipe.predict(Xtr))
            te = accuracy_score(yte, pipe.predict(Xte))
            print(f"alpha={alpha:<7} iter={it:<4}  train={tr:.3f}  test={te:.3f}")
