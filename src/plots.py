"""Şema ve grafik yardımcıları (tüm şekiller kodla üretilir)."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "savefig.bbox": "tight"})


def _box(ax, x, y, w, h, text, fc="#dbe9f6", ec="#2b5c8a", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)


def _arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#444"))


def draw_nested_flow(path):
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.4); ax.axis("off"); ax.grid(False)
    _box(ax, 3.9, 5.5, 3.2, .7, "bank-additional.csv\n4.119 gözlem (duration çıkarıldı)", "#eee", "#555", bold=True)
    _box(ax, 1.2, 4.3, 3.6, .7, "Geliştirme kümesi (%80)\nEDA, nested CV, arama, nihai eğitim", "#d8f0d8", "#2c7a2c")
    _box(ax, 6.7, 4.3, 3.2, .7, "Bağımsız test (%20)\nyalnızca nihai ölçüm", "#f8d9d9", "#a33")
    _arrow(ax, (5.2, 5.5), (3, 5.0)); _arrow(ax, (5.8, 5.5), (8.3, 5.0))
    _box(ax, .3, 2.9, 3.0, .8, "Dış CV (3 kat, stratified)\ndış eğitim | dış değerlendirme", "#fdf0c8", "#a8860f")
    _arrow(ax, (2.6, 4.3), (1.8, 3.7))
    _box(ax, 3.6, 2.9, 3.0, .8, "İç CV (3 kat) - dış eğitim içinde\n6 manuel + 6 otomatik aday", "#fdf0c8", "#a8860f")
    _arrow(ax, (3.3, 3.3), (3.6, 3.3))
    _box(ax, 6.9, 2.9, 3.8, .8, "İç eğitim -> fit (%85) + izleme (%15)\nÖn işleme yalnızca fit bölümünde öğrenilir", "#fdf0c8", "#a8860f")
    _arrow(ax, (6.6, 3.3), (6.9, 3.3))
    _box(ax, 3.6, 1.5, 3.0, .8, "İç doğrulama AP ortalaması\n-> her yöntemden 1 aday seçilir", "#e6dcf5", "#6a3fa0")
    _arrow(ax, (5.1, 2.9), (5.1, 2.3))
    _box(ax, .3, 1.5, 3.0, .8, "Seçilen aday dış eğitimde yeniden\neğitilir; dış kat bir kez ölçülür", "#e6dcf5", "#6a3fa0")
    _arrow(ax, (3.6, 1.9), (3.3, 1.9))
    _box(ax, 6.9, 1.5, 3.8, .8, "Referanslar: Dummy ve Logistic Regression\naynı dış katlarda değerlendirilir", "#e6dcf5", "#6a3fa0")
    _box(ax, 1.2, .15, 4.0, .8, "Tüm geliştirme kümesinde iç CV tekrarı\n-> nihai yöntem ve konfigürasyon", "#d8f0d8", "#2c7a2c")
    _arrow(ax, (2.0, 1.5), (2.8, .95))
    _box(ax, 6.0, .15, 4.7, .8, "Nihai eğitim (3 seed) -> kilitli tahminler (ayrı commit)\n-> test metrikleri, bootstrap GA, hata analizi", "#f8d9d9", "#a33")
    _arrow(ax, (5.2, .55), (6.0, .55))
    fig.savefig(path); plt.close(fig)


def draw_mlp(path, n_in, hidden, activation, n_params):
    sizes = [n_in] + list(hidden) + [1]
    names = ["Girdi\n(ön işlenmiş)"] + [f"Gizli {i + 1}\n{activation}" for i in range(len(hidden))] + ["Çıkış\n(logit)"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6)); ax.axis("off"); ax.grid(False)
    xs = np.linspace(.8, 7.2, len(sizes))
    ax.set_xlim(0, 9.4); ax.set_ylim(-.5, 4.4)
    for i, (x, s) in enumerate(zip(xs, sizes)):
        _box(ax, x - .45, 1.4, .9, 1.2, f"{s}\nnöron" if i else f"{s}\nözellik", "#dbe9f6" if 0 < i < len(sizes) - 1 else "#eee")
        ax.text(x, 3.0, names[i], ha="center", fontsize=8.5)
        if i:
            _arrow(ax, (xs[i - 1] + .5, 2.0), (x - .5, 2.0))
            ax.text((xs[i - 1] + x) / 2, 2.15, f"W{i}: {sizes[i - 1]}x{s}\n+ b{i}: {s}", ha="center", fontsize=7)
    _arrow(ax, (xs[-1] + .5, 2.0), (8.3, 2.0))
    _box(ax, 8.3, 1.55, 1.0, .9, "sigmoid\n-> p", "#fdf0c8", "#a8860f")
    terms = " + ".join(f"({sizes[i]}x{sizes[i + 1]}+{sizes[i + 1]})" for i in range(len(sizes) - 1))
    ax.text(4.7, .4, f"Öğrenilebilir parametre sayısı = {terms} = {n_params}", ha="center", fontsize=8.5)
    ax.text(4.7, -.1, "Eğitim: BCEWithLogitsLoss(logit, y)  |  Tahmin: p = sigmoid(logit), sınıf = (p >= 0.50)", ha="center", fontsize=8)
    fig.savefig(path); plt.close(fig)


def plot_confusion(ax, cm, title):
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12)
    ax.set_xticks([0, 1], ["Tahmin: no", "Tahmin: yes"]); ax.set_yticks([0, 1], ["Gerçek: no", "Gerçek: yes"])
    ax.set_title(title)


def plot_roc_pr(y, probas, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, p in probas.items():
        f, t, _ = roc_curve(y, p); axs[0].plot(f, t, label=name)
        pr, rc, _ = precision_recall_curve(y, p); axs[1].plot(rc, pr, label=name)
    axs[0].plot([0, 1], [0, 1], "k--", lw=.8); axs[0].set(xlabel="Yanlış pozitif oranı", ylabel="Duyarlılık", title="ROC eğrisi")
    axs[1].axhline(np.mean(y), color="k", ls="--", lw=.8, label="Sınıf oranı")
    axs[1].set(xlabel="Duyarlılık (Recall)", ylabel="Kesinlik (Precision)", title="Precision-Recall eğrisi")
    axs[0].legend(); axs[1].legend()
    fig.savefig(path); plt.close(fig)
