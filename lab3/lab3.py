import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# =====================================================================
# 1-2. ЗАГРУЗКА ДАННЫХ И РУЧНОЕ РАЗБИЕНИЕ НА TRAIN / TEST (70% / 30%)
# =====================================================================
df = pd.read_csv("slice_localization_data.csv")
print(f"Всего строк в исходной таблице: {len(df)}")

np.random.seed(42)
idx = np.random.permutation(len(df))
train_size = int(len(df) * 0.7)
train_df, test_df = df.iloc[idx[:train_size]], df.iloc[idx[train_size:]]

X_train = train_df.drop(columns=["patientId", "reference"]).values
y_train = train_df["reference"].values
X_test = test_df.drop(columns=["patientId", "reference"]).values
y_test = test_df["reference"].values
print(f"Train = {len(X_train)} строк, Test = {len(X_test)} строк")

# =====================================================================
# 3. ЛИНЕЙНАЯ РЕГРЕССИЯ (все 384 признака)
# =====================================================================
model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2_lin = r2_score(y_test, y_pred)

print("\n--- 1. Линейная регрессия (все 384 признака) ---")
print(f"MSE = {mse:.2f} | RMSE = {np.sqrt(mse):.2f} | R² = {r2_lin:.4f}")

plt.figure(1, figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.15, s=10, color="blue", label="Пациенты (test)")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         "r--", linewidth=2.5, label="Идеал (y_pred == y_test)")
plt.xlabel("Реальное положение среза (y_test)")
plt.ylabel("Предсказанное моделью (y_pred)")
plt.title(f"Линейная регрессия (R² = {r2_lin:.4f})")
plt.legend()
plt.grid(True)

# =====================================================================
# 4. ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ: Underfitting / Overfitting
#    PCA сжимает 384 признака в 1 компоненту для плоского графика
# =====================================================================
pca_1d = Pipeline([("scaler", StandardScaler()),
                   ("pca", PCA(n_components=1, random_state=42))])
X_1d = pca_1d.fit_transform(X_train).ravel()
X_1d_test = pca_1d.transform(X_test).ravel()

show_idx = np.random.choice(len(X_1d_test), size=400, replace=False)
X_grid = np.linspace(X_1d.min(), X_1d.max(), 1000)[:, np.newaxis]

degrees = [1, 4, 16]
fig, axes = plt.subplots(1, len(degrees), figsize=(18, 6), sharey=True)
fig.suptitle("Полиномиальная регрессия: Underfitting → Оптимум → Overfitting", fontsize=14)

for ax, d in zip(axes, degrees):
    pipe = Pipeline([("poly", PolynomialFeatures(degree=d, include_bias=False)),
                     ("lr", LinearRegression())])
    pipe.fit(X_1d[:, np.newaxis], y_train)
    y_te_pred = pipe.predict(X_1d_test[:, np.newaxis])

    ax.scatter(X_1d_test[show_idx], y_test[show_idx],
               marker="x", color="green", s=25, alpha=0.7, label="Test samples")
    ax.plot(X_grid, pipe.predict(X_grid), "r-", linewidth=2.5, label="Model")
    ax.set_xlabel("x (1-я главная компонента PCA)")
    ax.set_ylim(0, 105)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Degree {d}\nMSE = {mean_squared_error(y_test, y_te_pred):.2f} | "
                 f"R² = {r2_score(y_test, y_te_pred):.2f}")

axes[0].set_ylabel("y (reference)")
plt.tight_layout()

# =====================================================================
# 5. ТОЧНОСТЬ В ЗАВИСИМОСТИ ОТ СТЕПЕНИ (Train vs Test)
#    PCA сжимает 384 признака в 6 компонент. Train урезан до 10000 строк
#    (при степени 8 на 6 признаках получается 3003 столбца).
# =====================================================================
pca_nd = Pipeline([("scaler", StandardScaler()),
                   ("pca", PCA(n_components=6, random_state=42))])
X_tr_pca = pca_nd.fit_transform(X_train)[:10000]
y_tr_pca = y_train[:10000]
X_te_pca = pca_nd.transform(X_test)

deg_list = list(range(1, 9))
tr_r2, te_r2 = [], []

print("\n--- 2. Полиномиальная регрессия: зависимость R² от степени ---")
for d in deg_list:
    pipe = Pipeline([("poly", PolynomialFeatures(degree=d, include_bias=False)),
                     ("lr", LinearRegression())])
    pipe.fit(X_tr_pca, y_tr_pca)
    tr_r2.append(r2_score(y_tr_pca, pipe.predict(X_tr_pca)))
    te_r2.append(r2_score(y_test, pipe.predict(X_te_pca)))
    print(f"Степень {d}: Train R² = {tr_r2[-1]:.4f} | Test R² = {te_r2[-1]:.4f}")

plt.figure(3, figsize=(12, 7))
plt.plot(deg_list, tr_r2, "b-o", linewidth=2, label="Обучающая выборка (Train)")
plt.plot(deg_list, te_r2, "r-s", linewidth=2, label="Тестовая выборка (Test)")
plt.xlabel("Степень полиномиальной функции")
plt.ylabel("Точность (R²)")
plt.title("Зависимость точности от степени полинома")
plt.ylim(-0.5, 1.05)
plt.xticks(deg_list)
plt.legend()
plt.grid(True)

# =====================================================================
# 6. РЕГУЛЯРИЗАЦИЯ RIDGE: подбор alpha
#    Два эксперимента: на всей обучающей выборке данных много, и
#    регуляризация почти не нужна; на малой выборке она заметно помогает.
# =====================================================================
alphas = np.logspace(-2, 5, 30)
n_small = 400
experiments = [
    ("Вся обучающая выборка", X_train, y_train),
    (f"Малая выборка ({n_small} строк)", X_train[:n_small], y_train[:n_small]),
]

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Регуляризация Ridge: подбор коэффициента alpha", fontsize=14)

print("\n--- 3. Регуляризация Ridge ---")
for ax, (title, Xs, ys) in zip(axes, experiments):
    # масштабируем один раз на эксперимент, а не на каждый alpha
    scaler = StandardScaler().fit(Xs)
    Xs_sc, Xte_sc = scaler.transform(Xs), scaler.transform(X_test)

    tr, te = [], []
    for a in alphas:
        ridge = Ridge(alpha=a).fit(Xs_sc, ys)
        tr.append(r2_score(ys, ridge.predict(Xs_sc)))
        te.append(r2_score(y_test, ridge.predict(Xte_sc)))

    best_alpha = alphas[np.argmax(te)]
    alpha_cv = RidgeCV(alphas=alphas).fit(Xs_sc, ys).alpha_

    print(f"\n[{title}]")
    print(f"  Лучший alpha по Test R²: {best_alpha:.2f} (макс. Test R² = {max(te):.4f})")
    print(f"  alpha по RidgeCV (на train): {alpha_cv:.2f}")
    print(f"  Без регуляризации (alpha = {alphas[0]:.2g}): Test R² = {te[0]:.4f}")

    ax.semilogx(alphas, tr, "b-o", label="Train R²")
    ax.semilogx(alphas, te, "r-s", label="Test R²")
    ax.axvline(best_alpha, color="gray", linestyle="--", label=f"Best alpha ≈ {best_alpha:.2f}")
    ax.set_xlabel("Коэффициент регуляризации (alpha)")
    ax.set_ylabel("R²")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()