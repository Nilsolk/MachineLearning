import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans, AffinityPropagation, SpectralClustering, AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    silhouette_score,
    pairwise_distances,
)

# 1. загрузка данных
cols = ["STG", "SCG", "STR", "LPR", "PEG", " UNS"]
path = "Data_User_Modeling_Dataset_Hamdi Tolga KAHRAMAN.xls"
df1 = pd.read_excel(path, sheet_name="Training_Data", engine="calamine")[cols]
df2 = pd.read_excel(path, sheet_name="Test_Data", engine="calamine")[cols]
df = pd.concat([df1, df2], ignore_index=True)

class_names = ["Very Low", "Low", "Middle", "High"]
y_str = df[" UNS"].str.strip().replace({"very_low": "Very Low"})
y = y_str.map({name: i for i, name in enumerate(class_names)}).values
X = df[cols[:-1]].values
print(f"Всего строк: {len(df)} | Признаков: {X.shape[1]} | Классов: {len(class_names)}")

# 2. масштабирование
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# 3. базовые модели
km_base = KMeans(n_clusters=4, random_state=42).fit(X)
ap_base = AffinityPropagation(random_state=42).fit(X)
sp_base = SpectralClustering(n_clusters=4, random_state=42).fit(X)
ag_base = AgglomerativeClustering(n_clusters=4).fit(X)

print("\n--- Базовые модели ---")
for name, lbl in [
    ("KMeans", km_base.labels_),
    ("AffinityPropagation", ap_base.labels_),
    ("SpectralClustering", sp_base.labels_),
    ("AgglomerativeClustering", ag_base.labels_),
]:
    n_cl = len(np.unique(lbl))
    ari = adjusted_rand_score(y, lbl)
    ami = adjusted_mutual_info_score(y, lbl)
    v = v_measure_score(y, lbl)
    sil = silhouette_score(X, lbl)
    print(f"  {name:24s}: k={n_cl:2d} | ARI = {ari:.4f} | AMI = {ami:.4f} | V = {v:.4f} | Sil = {sil:.4f}")

# 4. Эксперимент 1: число кластеров (KMeans) и тип связи (AgglomerativeClustering)
k_list = list(range(2, 9))
inertias = []

print("\n--- Эксперимент 1: метод локтя (KMeans) и linkage (AgglomerativeClustering) ---")
print("KMeans (inertia):")
for k in k_list:
    model = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X)
    inertias.append(model.inertia_)
    print(f"  k={k}: Inertia = {model.inertia_:.2f} | ARI = {adjusted_rand_score(y, model.labels_):.4f}")

link_list = ["ward", "complete", "average", "single"]
agg_ari, agg_ami = [], []

print("AgglomerativeClustering (linkage):")
for link in link_list:
    model = AgglomerativeClustering(n_clusters=4, linkage=link).fit(X)
    ari = adjusted_rand_score(y, model.labels_)
    ami = adjusted_mutual_info_score(y, model.labels_)
    agg_ari.append(ari)
    agg_ami.append(ami)
    print(f"  linkage={link:8s}: ARI = {ari:.4f} | AMI = {ami:.4f}")

best_linkage = link_list[int(np.argmax(agg_ari))]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Эксперимент 1: Выбор k (KMeans) и типа связи (AgglomerativeClustering)", fontsize=13)

axes[0].plot(k_list, inertias, "b-o", label="Inertia")
axes[0].axvline(4, color="gray", linestyle="--", label="k = 4 (число классов)")
axes[0].set_title("KMeans (метод локтя)")
axes[0].set_xlabel("Число кластеров k")
axes[0].set_ylabel("Inertia")
axes[0].legend()
axes[0].grid(True)

x_pos = np.arange(len(link_list))
w = 0.35
axes[1].bar(x_pos - w / 2, agg_ari, w, label="ARI", color="steelblue")
axes[1].bar(x_pos + w / 2, agg_ami, w, label="AMI", color="tomato")
for i in range(len(link_list)):
    axes[1].text(x_pos[i] - w / 2, agg_ari[i] + 0.01, f"{agg_ari[i]:.3f}", ha="center", fontsize=8)
    axes[1].text(x_pos[i] + w / 2, agg_ami[i] + 0.01, f"{agg_ami[i]:.3f}", ha="center", fontsize=8)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(link_list)
axes[1].set_ylim(0, 0.57)
axes[1].set_title("AgglomerativeClustering (linkage)")
axes[1].set_xlabel("linkage")
axes[1].set_ylabel("Значение метрики")
axes[1].legend()
axes[1].grid(True, axis="y")

plt.tight_layout()
plt.savefig("exp1_elbow_and_linkage.png", dpi=130)

# 5. Эксперимент 2: подбор n_neighbors (SpectralClustering) и preference (AffinityPropagation)
nn_list = [5, 8, 10, 15, 20, 30]
spec_ari, spec_ami = [], []

print("\n--- Эксперимент 2: SpectralClustering и AffinityPropagation ---")
print("SpectralClustering (nearest_neighbors):")
for nn in nn_list:
    model = SpectralClustering(n_clusters=4, affinity="nearest_neighbors", n_neighbors=nn, random_state=42).fit(X)
    ari = adjusted_rand_score(y, model.labels_)
    ami = adjusted_mutual_info_score(y, model.labels_)
    spec_ari.append(ari)
    spec_ami.append(ami)
    print(f"  n_neighbors={nn:2d}: ARI = {ari:.4f} | AMI = {ami:.4f}")

best_nn = nn_list[int(np.argmax(spec_ari))]

med_sim = float(np.median(-pairwise_distances(X, metric="sqeuclidean")))
mult_list = [5, 10, 15, 20]
ap_ari, ap_ami, ap_ncl = [], [], []

print("AffinityPropagation (damping=0.7):")
for m in mult_list:
    model = AffinityPropagation(damping=0.7, preference=med_sim * m, max_iter=500, random_state=42).fit(X)
    ari = adjusted_rand_score(y, model.labels_)
    ami = adjusted_mutual_info_score(y, model.labels_)
    n_cl = len(np.unique(model.labels_))
    ap_ari.append(ari)
    ap_ami.append(ami)
    ap_ncl.append(n_cl)
    print(f"  mult={m:2d} (pref={med_sim * m:6.2f}): clusters={n_cl} | ARI = {ari:.4f} | AMI = {ami:.4f}")

best_mult = next((m for m, k in zip(mult_list, ap_ncl) if k == 4), mult_list[int(np.argmax(ap_ari))])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Эксперимент 2: Подбор параметров SpectralClustering и AffinityPropagation", fontsize=13)

axes[0].plot(nn_list, spec_ari, "b-o", label="ARI")
axes[0].plot(nn_list, spec_ami, "r-s", label="AMI")
axes[0].axvline(best_nn, color="gray", linestyle="--", label=f"Лучший n_neighbors = {best_nn}")
axes[0].set_title("SpectralClustering (nearest_neighbors)")
axes[0].set_xlabel("n_neighbors")
axes[0].set_ylabel("Значение метрики")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(mult_list, ap_ari, "b-o", label="ARI")
axes[1].plot(mult_list, ap_ami, "r-s", label="AMI")
for m, val, k in zip(mult_list, ap_ami, ap_ncl):
    axes[1].text(m, val + 0.01, f"k={k}", ha="center", fontsize=9)
axes[1].axvline(best_mult, color="gray", linestyle="--", label=f"4 кластера (mult = {best_mult})")
axes[1].set_ylim(0.1, 0.42)
axes[1].set_title("AffinityPropagation (preference)")
axes[1].set_xlabel("Множитель медианы сходства (mult)")
axes[1].set_ylabel("Значение метрики")
axes[1].legend(loc="lower right")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("exp2_spectral_and_affinity.png", dpi=130)

# 6. ИТОГОВЫЕ МОДЕЛИ С ЛУЧШИМИ ПАРАМЕТРАМИ И СРАВНЕНИЕ
km_best = KMeans(n_clusters=4, n_init=50, random_state=42).fit(X)
ap_best = AffinityPropagation(damping=0.7, preference=med_sim * best_mult, max_iter=500, random_state=42).fit(X)
sp_best = SpectralClustering(n_clusters=4, affinity="nearest_neighbors", n_neighbors=best_nn, random_state=42).fit(X)
ag_best = AgglomerativeClustering(n_clusters=4, linkage=best_linkage).fit(X)

models_best = [
    ("KMeans", km_best.labels_),
    ("AffinityPropagation", ap_best.labels_),
    ("SpectralClustering", sp_best.labels_),
    ("AgglomerativeClustering", ag_best.labels_),
]

print("\n=== ИТОГОВЫЕ РЕЗУЛЬТАТЫ (лучшие параметры) ===")
names, ari_list, ami_list, v_list, sil_list = [], [], [], [], []
for name, lbl in models_best:
    ari = adjusted_rand_score(y, lbl)
    ami = adjusted_mutual_info_score(y, lbl)
    hom = homogeneity_score(y, lbl)
    comp = completeness_score(y, lbl)
    v = v_measure_score(y, lbl)
    sil = silhouette_score(X, lbl)
    names.append(name)
    ari_list.append(ari)
    ami_list.append(ami)
    v_list.append(v)
    sil_list.append(sil)
    print(f"  {name:24s}: ARI={ari:.4f} | AMI={ami:.4f} | Hom={hom:.4f} | Comp={comp:.4f} | V={v:.4f} | Sil={sil:.4f}")

best_algo_name = names[int(np.argmax(ari_list))]
print(f"\nНаилучший алгоритм: {best_algo_name} (ARI = {max(ari_list):.4f})")

# График 3: Итоговое сравнение метрик
plt.figure(figsize=(10, 5))
x = np.arange(len(names))
w = 0.2
for idx, (label, vals) in enumerate([("ARI", ari_list), ("AMI", ami_list), ("V-measure", v_list), ("Silhouette", sil_list)]):
    offset = (idx - 1.5) * w
    plt.bar(x + offset, vals, w, label=label)
    for i, val in enumerate(vals):
        plt.text(x[i] + offset, val + 0.008, f"{val:.3f}", ha="center", fontsize=8)
plt.xticks(x, names)
plt.ylim(0, 0.58)
plt.ylabel("Значение метрики")
plt.title("Итоговое сравнение 4 алгоритмов кластеризации")
plt.legend()
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig("exp3_comparison.png", dpi=130)

# График 4: Разделение выборки на 4 класса в признаках (LPR, PEG)
fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
fig.suptitle("Сравнение истинных классов и кластеров 4 алгоритмов (LPR, PEG)", fontsize=13)

for i, cname in enumerate(class_names):
    axes[0, 0].scatter(X[y == i, 3], X[y == i, 4], s=25, alpha=0.8, label=cname)
axes[0, 0].set_title("Истинные классы (UNS)")
axes[0, 0].legend(fontsize=8)
axes[0, 0].grid(True, alpha=0.3)

plot_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
for ax, (name, lbl), ari in zip(plot_axes, models_best, ari_list):
    order = sorted(np.unique(lbl), key=lambda c: X[lbl == c, 4].mean())
    for new_id, cl in enumerate(order):
        m = lbl == cl
        ax.scatter(X[m, 3], X[m, 4], s=25, alpha=0.8, label=f"Кластер {new_id}")
    ax.set_title(f"{name} (ARI = {ari:.3f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

axes[1, 2].axis("off")
for ax in axes[1, :2]:
    ax.set_xlabel("LPR (экзамен по смежным темам)")
for ax in axes[:, 0]:
    ax.set_ylabel("PEG (экзамен по целевым темам)")

plt.tight_layout()
plt.savefig("exp4_clusters.png", dpi=130)

plt.show()
