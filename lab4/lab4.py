import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


df1 = pd.read_csv("isolet/isolet1+2+3+4.data", header=None)
df2 = pd.read_csv("isolet/isolet5.data", header=None)
df = pd.concat([df1, df2], ignore_index=True)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"Всего строк: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")

# 2. масштабирование
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. обучение и точность моделей
perc = Perceptron(random_state=42)
perc.fit(X_train, y_train)
perc_train_acc = accuracy_score(y_train, perc.predict(X_train))
perc_test_acc = accuracy_score(y_test, perc.predict(X_test))

mlp = MLPClassifier(max_iter=500, random_state=42)
mlp.fit(X_train, y_train)
mlp_train_acc = accuracy_score(y_train, mlp.predict(X_train))
mlp_test_acc = accuracy_score(y_test, mlp.predict(X_test))

print("\n--- Базовые модели ---")
print(f"Perceptron:    Train accuracy = {perc_train_acc:.4f} | Test accuracy = {perc_test_acc:.4f}")
print(f"MLPClassifier: Train accuracy = {mlp_train_acc:.4f} | Test accuracy = {mlp_test_acc:.4f}")

# 4. подбор кофэциента обучения
lr_list = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05]
mlp_lr_train, mlp_lr_test = [], []

print("\n--- Эксперимент 1: коэффициент обучения ---")
print("MLPClassifier:")
for lr in lr_list:
    model = MLPClassifier(learning_rate_init=lr, max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    tr = accuracy_score(y_train, model.predict(X_train))
    te = accuracy_score(y_test, model.predict(X_test))
    mlp_lr_train.append(tr)
    mlp_lr_test.append(te)
    print(f"  lr={lr}: Train = {tr:.4f} | Test = {te:.4f}")

best_lr = lr_list[np.argmax(mlp_lr_test)]

eta_list = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]
perc_eta_train, perc_eta_test = [], []

print("Perceptron (eta0):")
for eta in eta_list:
    model = Perceptron(eta0=eta, random_state=42)
    model.fit(X_train, y_train)
    tr = accuracy_score(y_train, model.predict(X_train))
    te = accuracy_score(y_test, model.predict(X_test))
    perc_eta_train.append(tr)
    perc_eta_test.append(te)
    print(f"  eta0={eta}: Train = {tr:.4f} | Test = {te:.4f}")

best_eta = eta_list[np.argmax(perc_eta_test)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Эксперимент 1: Подбор коэффициента обучения", fontsize=13)

axes[0].semilogx(lr_list, mlp_lr_train, "b-o", label="Train")
axes[0].semilogx(lr_list, mlp_lr_test, "r-s", label="Test")
axes[0].axvline(best_lr, color="gray", linestyle="--", label=f"Лучший lr = {best_lr}")
axes[0].set_title("MLPClassifier (learning_rate_init)")
axes[0].set_xlabel("learning_rate_init")
axes[0].set_ylabel("Точность (Accuracy)")
axes[0].legend()
axes[0].grid(True)

axes[1].semilogx(eta_list, perc_eta_train, "b-o", label="Train")
axes[1].semilogx(eta_list, perc_eta_test, "r-s", label="Test")
axes[1].axvline(best_eta, color="gray", linestyle="--", label=f"Лучший eta0 = {best_eta}")
axes[1].set_title("Perceptron (eta0)")
axes[1].set_xlabel("eta0")
axes[1].set_ylabel("Точность (Accuracy)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("exp1_learning_rate.png", dpi=130)

# 5.ПОДБОР ПАРАМЕТРА РЕГУЛЯРИЗАЦИИ (alpha)
alpha_list = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]
mlp_alp_train, mlp_alp_test = [], []

print("\n--- Эксперимент 2: параметр регуляризации (alpha) ---")
print("MLPClassifier (L2-регуляризация):")
for a in alpha_list:
    model = MLPClassifier(learning_rate_init=best_lr, alpha=a, max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    tr = accuracy_score(y_train, model.predict(X_train))
    te = accuracy_score(y_test, model.predict(X_test))
    mlp_alp_train.append(tr)
    mlp_alp_test.append(te)
    print(f"  alpha={a}: Train = {tr:.4f} | Test = {te:.4f}")

best_alpha = alpha_list[np.argmax(mlp_alp_test)]

perc_alphas = [1e-6, 1e-5, 1e-4, 1e-3]
perc_l1_test, perc_l2_test = [], []

print("Perceptron (L1 и L2 регуляризация):")
for a in perc_alphas:
    m1 = Perceptron(penalty="l1", alpha=a, eta0=best_eta, random_state=42)
    m1.fit(X_train, y_train)
    te1 = accuracy_score(y_test, m1.predict(X_test))
    perc_l1_test.append(te1)

    m2 = Perceptron(penalty="l2", alpha=a, eta0=best_eta, random_state=42)
    m2.fit(X_train, y_train)
    te2 = accuracy_score(y_test, m2.predict(X_test))
    perc_l2_test.append(te2)

    print(f"  alpha={a}: L1 Test = {te1:.4f} | L2 Test = {te2:.4f}")

best_perc_pen = "l1"
best_perc_alpha = perc_alphas[np.argmax(perc_l1_test)]
if max(perc_l2_test) > max(perc_l1_test):
    best_perc_pen = "l2"
    best_perc_alpha = perc_alphas[np.argmax(perc_l2_test)]
if perc_test_acc > max(max(perc_l1_test), max(perc_l2_test)):
    best_perc_pen = None
    best_perc_alpha = 1e-4

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Эксперимент 2: Подбор параметра регуляризации (alpha)", fontsize=13)

axes[0].semilogx(alpha_list, mlp_alp_train, "b-o", label="Train")
axes[0].semilogx(alpha_list, mlp_alp_test, "r-s", label="Test")
axes[0].axvline(best_alpha, color="gray", linestyle="--", label=f"Лучший alpha = {best_alpha}")
axes[0].set_title("MLPClassifier (alpha)")
axes[0].set_xlabel("alpha")
axes[0].set_ylabel("Точность (Accuracy)")
axes[0].legend()
axes[0].grid(True)

axes[1].semilogx(perc_alphas, perc_l1_test, "g-o", label="L1 (Test)")
axes[1].semilogx(perc_alphas, perc_l2_test, "r-s", label="L2 (Test)")
axes[1].axhline(perc_test_acc, color="gray", linestyle="--",
                label=f"Без регуляризации ({perc_test_acc:.4f})")
axes[1].set_title("Perceptron (penalty и alpha)")
axes[1].set_xlabel("alpha")
axes[1].set_ylabel("Точность (Accuracy)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("exp2_regularization.png", dpi=130)

# 6.ПОДБОР ФУНКЦИИ ОПТИМИЗАЦИИ (solver)
solvers = ["lbfgs", "sgd", "adam"]
sol_train, sol_test = [], []

print("\n--- Эксперимент 3: функция оптимизации (solver для MLPClassifier) ---")
for s in solvers:
    model = MLPClassifier(solver=s, learning_rate_init=best_lr, alpha=best_alpha,
                          max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    tr = accuracy_score(y_train, model.predict(X_train))
    te = accuracy_score(y_test, model.predict(X_test))
    sol_train.append(tr)
    sol_test.append(te)
    print(f"  solver={s}: Train = {tr:.4f} | Test = {te:.4f}")

best_solver = solvers[np.argmax(sol_test)]

plt.figure(figsize=(8, 5))
x = np.arange(len(solvers))
w = 0.35
plt.bar(x - w / 2, sol_train, w, label="Train", color="steelblue")
plt.bar(x + w / 2, sol_test, w, label="Test", color="tomato")
for i in range(len(solvers)):
    plt.text(x[i] - w / 2, sol_train[i] + 0.003, f"{sol_train[i]:.3f}", ha="center", fontsize=9)
    plt.text(x[i] + w / 2, sol_test[i] + 0.003, f"{sol_test[i]:.3f}", ha="center", fontsize=9)
plt.xticks(x, solvers)
plt.ylim(0.85, 1.03)
plt.xlabel("Функция оптимизации (solver)")
plt.ylabel("Точность (Accuracy)")
plt.title("Эксперимент 3: Сравнение функций оптимизации MLPClassifier")
plt.legend(loc="lower right")
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig("exp3_optimizer.png", dpi=130)

# 7. ИТОГОВЫЕ МОДЕЛИ С ЛУЧШИМИ ПАРАМЕТРАМИ
perc_best = Perceptron(penalty=best_perc_pen, alpha=best_perc_alpha, eta0=best_eta, random_state=42)
perc_best.fit(X_train, y_train)

mlp_best = MLPClassifier(solver=best_solver, learning_rate_init=best_lr, alpha=best_alpha,
                         max_iter=500, random_state=42)
mlp_best.fit(X_train, y_train)

print("\n=== ИТОГОВЫЕ РЕЗУЛЬТАТЫ ===")
print(f"Perceptron (базовый):    Train = {perc_train_acc:.4f} | Test = {perc_test_acc:.4f}")
print(f"Perceptron (лучший):     Train = {accuracy_score(y_train, perc_best.predict(X_train)):.4f} | "
      f"Test = {accuracy_score(y_test, perc_best.predict(X_test)):.4f} "
      f"(eta0={best_eta}, penalty={best_perc_pen}, alpha={best_perc_alpha})")
print(f"MLPClassifier (базовый): Train = {mlp_train_acc:.4f} | Test = {mlp_test_acc:.4f}")
print(f"MLPClassifier (лучший):  Train = {accuracy_score(y_train, mlp_best.predict(X_train)):.4f} | "
      f"Test = {accuracy_score(y_test, mlp_best.predict(X_test)):.4f} "
      f"(solver={best_solver}, lr={best_lr}, alpha={best_alpha})")

plt.show()
