CELLS = [
("md", """# 01 - Veri, Bölme ve Keşifsel Veri Analizi (EDA)
**Öğrenci no:** 254312024 | **Temel seed = 12024 + 2026 = 14050**

Bu defter: (1) ham veriyi doğrular, (2) %80/%20 stratified bölmeyi yapar, (3) **yalnızca geliştirme kümesinde** EDA yürütür,
(4) hipotezleri yazar ve (5) manuel/otomatik aday konfigürasyonlarını nested CV başlamadan **dondurup commit eder**.
Çalıştırma: proje kök klasöründen (`Vize/`) açın; Colab'da depoyu klonlayıp aynı klasör yapısını kullanın."""),
("code", """import sys, warnings
sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
import ysa, plots
from ysa import *
warnings.filterwarnings("ignore")
seed_everything()
pd.set_option("display.width", 200, "display.max_columns", 40)
seeds = seed_table(); seeds.to_csv(RESULTS / "seeds.csv", index=False); seeds"""),
("md", "## 1. Ham veriyi doğrulama\nDeğişken adları, tipler ve hedef etiketleri kontrol edilir. `duration` modelden çıkarılır (görüşme öncesi bilinmez; karar performansa bakılmadan verilmiştir)."),
("code", """raw = load_raw()
print("Boyut:", raw.shape, "| Hedef etiketler:", raw["y"].unique())
print("Tam kopya satır (ham, duration dahil):", int(raw.duplicated().sum()))
X_all, y_all = prepare_xy(raw)
print("duration çıkarıldıktan sonra girdi sayısı (pdays bayrağı dahil):", X_all.shape[1])
dup_feat = X_all.assign(y=y_all).duplicated(keep=False)
print("duration çıkarıldıktan sonra özellik+hedef bakımından aynı olan kayıt sayısı:", int(dup_feat.sum()))
raw.dtypes.to_frame("dtype").T"""),
("md", "## 2. Stratified %80 geliştirme / %20 bağımsız test bölmesi"),
("code", """idx = np.arange(len(raw))
dev_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=y_all, random_state=sub_seed("split"))
dev_idx, test_idx = np.sort(dev_idx), np.sort(test_idx)
split = pd.DataFrame({"orig_index": np.r_[dev_idx, test_idx], "set": ["development"] * len(dev_idx) + ["test"] * len(test_idx)})
split.to_csv(RESULTS / "dataset_split.csv", index=False)
ratio = pd.DataFrame({"set": ["all", "development", "test"], "n": [len(idx), len(dev_idx), len(test_idx)],
    "n_yes": [int(y_all.sum()), int(y_all[dev_idx].sum()), int(y_all[test_idx].sum())]})
ratio["yes_pct"] = 100 * ratio.n_yes / ratio.n
ratio.to_csv(RESULTS / "class_ratio_split.csv", index=False); ratio"""),
("code", """# Tamamen aynı kayıtların bölünmeler arasındaki durumu (yalnızca girdi özellikleri üzerinden, test etiketine bakılmadan)
key = X_all.apply(lambda r: "|".join(map(str, r.values)), axis=1)
dup_keys = key[key.duplicated(keep=False)]
dev_keys, test_keys = set(key.iloc[dev_idx]), set(key.iloc[test_idx])
cross = len(set(dup_keys) & dev_keys & test_keys)
dup_info = {"ayni_ozellikli_kayit_sayisi": int(len(dup_keys)), "benzersiz_tekrar_grubu": int(dup_keys.nunique()),
            "hem_gelistirme_hem_testte_gorulen_grup": int(cross)}
save_json(dup_info, RESULTS / "duplicate_check.json"); dup_info"""),
("md", """**Kopya kayıt kararı:** Kimlik bilgisi olmadığı için aynı özellik değerlerine sahip kayıtların aynı kişiye ait olup olmadığı bilinemez. Kayıtlar silinmedi; bölme ve CV katlarında rastgele (stratified) işlendi. Bu, kişi/zaman bazlı genellemeyi kanıtlamadığı gibi, az sayıdaki özdeş kaydın iki tarafa düşmesi olasılığını da barındırır (yukarıdaki sayılar raporlanmıştır)."""),
("md", "## 3. EDA (yalnızca geliştirme kümesi)"),
("code", """dev = raw.iloc[dev_idx].drop(columns="duration").reset_index(drop=True)
Xd, yd = prepare_xy(raw.iloc[dev_idx].reset_index(drop=True))
num_raw = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
overview = pd.DataFrame({"özellik": dev.drop(columns="y").columns,
    "tür": ["sayısal" if c in num_raw else "kategorik" for c in dev.drop(columns="y").columns],
    "benzersiz": [dev[c].nunique() for c in dev.drop(columns="y").columns],
    "eksik(NaN)": [int(dev[c].isna().sum()) for c in dev.drop(columns="y").columns],
    "unknown": [int((dev[c] == "unknown").sum()) if c not in num_raw else 0 for c in dev.drop(columns="y").columns],
    "özel kod": [int((dev[c] == 999).sum()) if c == "pdays" else (int((dev[c] == "nonexistent").sum()) if c == "poutcome" else 0) for c in dev.drop(columns="y").columns]})
overview.to_csv(RESULTS / "eda_overview.csv", index=False)
print("Geliştirme kümesi:", dev.shape, "| tam kopya satır:", int(dev.duplicated().sum()))
overview"""),
("code", """cls = dev["y"].value_counts().rename_axis("sınıf").reset_index(name="n"); cls["yüzde"] = 100 * cls.n / cls.n.sum()
cls.to_csv(RESULTS / "eda_class_distribution.csv", index=False)
fig, ax = plt.subplots(figsize=(4, 3)); sns.barplot(data=cls, x="sınıf", y="n", ax=ax, hue="sınıf", legend=False)
for i, r in cls.iterrows(): ax.text(i, r.n, f"{r.n} (%{r['yüzde']:.1f})", ha="center", va="bottom")
ax.set_title("Sınıf dağılımı (geliştirme)"); ax.set_ylim(0, cls.n.max() * 1.15); fig.savefig(FIGS / "fig_eda_class_distribution.png"); plt.show(); cls"""),
("code", """d = dev[num_raw]
desc = pd.DataFrame({"ortalama": d.mean(), "medyan": d.median(), "SD": d.std(), "IQR": d.quantile(.75) - d.quantile(.25),
                     "min": d.min(), "max": d.max()})
desc.to_csv(RESULTS / "eda_numeric_descriptives.csv"); desc.round(3)"""),
("code", """fig, axs = plt.subplots(2, 9, figsize=(24, 5.5))
for i, c in enumerate(num_raw):
    axs[0, i].hist(dev[c], bins=30, color="#4c78a8"); axs[0, i].set_title(c, fontsize=9)
    axs[1, i].boxplot(dev[c], vert=False, flierprops={"markersize": 2}); axs[1, i].set_yticks([])
axs[0, 0].set_ylabel("Histogram"); axs[1, 0].set_ylabel("Boxplot")
fig.suptitle("Sayısal özelliklerin dağılımı (pdays için 999 dahil, ham değer)"); fig.tight_layout()
fig.savefig(FIGS / "fig_eda_numeric_hist_box.png"); plt.show()"""),
("code", """cat_cols = CAT_COLS
tabs = []
for c in cat_cols:
    t = dev.groupby(c)["y"].agg(n="size", yes=lambda s: (s == "yes").sum()).reset_index().rename(columns={c: "kategori"})
    t.insert(0, "özellik", c); t["yüzde"] = 100 * t.n / t.n.sum(); t["yes_oranı_%"] = 100 * t.yes / t.n; tabs.append(t)
cat_freq = pd.concat(tabs); cat_freq.to_csv(RESULTS / "eda_categorical_frequencies.csv", index=False)
fig, axs = plt.subplots(2, 5, figsize=(22, 8))
for ax, c in zip(axs.ravel(), cat_cols):
    t = cat_freq[cat_freq["özellik"] == c].sort_values("n", ascending=False)
    ax.bar(t["kategori"], t.n, color=["#e45756" if k == "unknown" else "#4c78a8" for k in t["kategori"]]); ax.set_title(c)
    ax.tick_params(axis="x", rotation=60)
fig.suptitle("Kategorik özelliklerin frekansları ('unknown' kırmızı)"); fig.tight_layout()
fig.savefig(FIGS / "fig_eda_categorical_bars.png"); plt.show()
unk = cat_freq[cat_freq["kategori"] == "unknown"][["özellik", "n", "yüzde", "yes_oranı_%"]]; unk"""),
("code", """base_rate = 100 * (dev["y"] == "yes").mean()
pd2 = pd.DataFrame({"pdays": ["999 (daha önce temas yok)", "!= 999"], "n": [(dev.pdays == 999).sum(), (dev.pdays != 999).sum()],
                    "yes_oranı_%": [100 * (dev[dev.pdays == 999]["y"] == "yes").mean(), 100 * (dev[dev.pdays != 999]["y"] == "yes").mean()]})
pd2.to_csv(RESULTS / "eda_pdays_special_code.csv", index=False); print("Genel yes oranı %:", round(base_rate, 2)); pd2"""),
("code", """corr = dev[num_raw].corr()
corr.to_csv(RESULTS / "eda_correlation.csv")
fig, ax = plt.subplots(figsize=(7.5, 6)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Sayısal özelliklerin Pearson korelasyonu (geliştirme)"); fig.savefig(FIGS / "fig_eda_correlation.png"); plt.show()
high = [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(num_raw) for b in num_raw[i + 1:] if abs(corr.loc[a, b]) > .8]; high"""),
("code", """by_cls = dev.groupby("y")[num_raw].agg(["mean", "median"]).T.unstack(level=1)
by_cls.columns = [f"{a}_{b}" for a, b in by_cls.columns]
by_cls.to_csv(RESULTS / "eda_numeric_by_class.csv"); by_cls.round(3)"""),
("code", """q1, q3 = dev[num_raw].quantile(.25), dev[num_raw].quantile(.75); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out = pd.DataFrame({"alt_sınır": lo, "üst_sınır": hi, "aykırı_n": [int(((dev[c] < lo[c]) | (dev[c] > hi[c])).sum()) for c in num_raw]})
out["aykırı_%"] = 100 * out.aykırı_n / len(dev)
out.loc["pdays", ["aykırı_n", "aykırı_%"]] = [int(((dev.pdays < lo.pdays) | (dev.pdays > hi.pdays)).sum()), np.nan]
out.to_csv(RESULTS / "eda_outliers_iqr.csv"); out.round(3)"""),
("md", """**Aykırı değer önerisi:** Satırlar silinmeyecek. `campaign`, `previous`, `age` gibi sağa çarpık değişkenlerde, eğitim katında öğrenilen %1-%99 yüzdeliklerine göre **kırpma (clipping)** aday ön işleme seçeneği olarak otomatik aramada bulunur. `pdays=999` aykırı değer değil, "daha önce temas yok" kodudur; ayrı ikili bayrak (`pdays_contacted_before`) ve eğitim katında öğrenilen medyanla tamamlanan sayısal `pdays` olarak ele alınır. `unknown` kategorileri NaN sayılmaz, ayrı kategori olarak one-hot kodlanır.

## 4. Test edilebilir deney hipotezleri
- **H1 (optimizer):** Eşit öğrenme oranında (1e-3) SGD+Momentum, uyarlanabilir adım boyutlu Adam/AdamW'a göre daha yavaş yakınsar; 150 epoch/erken durdurma sınırında iç CV AP değeri daha düşük kalır (M3 < M1, M2). Adam ve AdamW arasındaki fark küçük olacaktır (M1 ~ M2), çünkü weight decay çok küçüktür.
- **H2 (ölçekleme):** Sayısal özelliklerin ölçekleri çok farklı (nr.employed ~5000, emp.var.rate ~ ±3). Ölçek duyarlı MLP için MinMax (M4) ve Standard (M1) benzer sonuç verir; fark küçüktür, çarpık değişkenlerde aykırı değer kırpma/RobustScaler küçük bir iyileşme sağlayabilir.
- **H3 (kapasite):** Sınıf oranı ~%11 ve etkili sinyal az sayıda değişkende (makro-ekonomik göstergeler, poutcome, contact, month) toplanıyor; bu nedenle daha derin ağ (M5: 64-32) belirgin iyileşme getirmez, aşırı öğrenme eğilimi artar.
- **H4 (scheduler):** İzleme BCE'si plato yaptığında öğrenme oranını yarıya indirmek (M1) kapalı scheduler'a (M6) göre daha kararlı bir en iyi epoch ve eşit ya da biraz yüksek AP verir.
- **H5 (sınıf dengesizliği):** Sınıflar dengesiz olduğu için Accuracy yanıltıcıdır (hepsini "no" demek ~%89); 0.50 eşiğinde duyarlılık düşük, özgüllük yüksek kalır. Bu nedenle model seçimi AP ile yapılır ve Dummy (prior) AP ~ sınıf oranı taban çizgisini verir.
- **H6 (doğrusal referans):** Veri küçük (yaklaşık 3.3 bin eğitim gözlemi) ve etkili sinyal az sayıda değişkende yoğun olduğundan, doğrusal Logistic Regression referansı MLP ile yarışabilir düzeyde olacaktır (MLP'nin kazancı küçük ya da yok olabilir)."""),
("code", """hyp = '''H1 Optimizer: SGD+Momentum aynı LR=1e-3 ile Adam/AdamW'dan daha yavasdir (M3 < M1, M2); Adam ~ AdamW.
H2 Olcekleme: MinMax (M4) ve Standard (M1) benzer; kirpma/RobustScaler kucuk iyilestirme saglayabilir.
H3 Kapasite: Daha derin ag (M5) belirgin iyilestirme getirmez, asiri ogrenme egilimi artar.
H4 Scheduler: ReduceLROnPlateau (M1) kapaliya (M6) gore esit/biraz yuksek AP ve daha kararli en iyi epoch verir.
H5 Sinif dengesizligi: Accuracy yaniltici; 0.50 esiginde duyarlilik dusuk, ozgullu yuksek. Secim AP ile yapilir.
H6 Dogrusal referans: Logistic Regression MLP ile yarisabilir duzeydedir.
'''
(CONFIGS / "hypotheses.txt").write_text(hyp, encoding="utf-8")
print("Hipotezler configs/hypotheses.txt dosyasına kaydedildi.")"""),
("md", "## 5. Şekil: veri bölünmesi ve nested CV akışı"),
("code", """plots.draw_nested_flow(FIGS / "fig_flow_nested_cv.png")
from IPython.display import Image; Image(str(FIGS / "fig_flow_nested_cv.png"))"""),
("md", """## 6. Konfigürasyonların dondurulması
M1-M6 (hipotezlere dayalı manuel) ve R1-R6 (Random Search, her optimizer için tam 2 aday) **nested CV başlamadan ve hiçbir dış/test sonucu görülmeden** üretilip `configs/` altına kaydedilir ve ayrı commit ile saklanır."""),
("code", """manual, rnd = manual_candidates(), random_candidates()
save_json(SEARCH_SPACE, CONFIGS / "search_space.json")
save_json(manual, CONFIGS / "manual_candidates.json")
save_json(rnd, CONFIGS / "random_candidates.json")
save_json({"base_seed": BASE_SEED, "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE, "monitor_fraction": MONITOR_FRAC,
           "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "factor": SCHED_FACTOR, "patience": SCHED_PATIENCE, "min_lr": MIN_LR},
           "loss": "BCEWithLogitsLoss", "threshold": THRESHOLD, "primary_metric": "average_precision",
           "outer_cv": {"n_splits": 3, "shuffle": True, "random_state": sub_seed("outer_cv")},
           "inner_cv": {"n_splits": 3, "shuffle": True, "random_state_rule": "sub_seed('inner_cv_<outer_fold>')"},
           "random_search_seed": sub_seed("random_search")}, CONFIGS / "training_settings.json")
pd.DataFrame([cfg_row(c) for c in manual + rnd]).to_csv(CONFIGS / "all_candidates.csv", index=False)
pd.DataFrame([cfg_row(c) for c in manual + rnd])"""),
("code", """Path = ysa.Path
(ROOT / ".gitignore").write_text("__pycache__/\\n.ipynb_checkpoints/\\ndata/bank-additional.csv\\n", encoding="utf-8")
rec = git_commit("Konfigurasyonlar, hipotezler ve veri bolmesi nested CV oncesinde donduruldu",
                 ["configs", "results/dataset_split.csv", "results/seeds.csv", "src", ".gitignore"])
rec"""),
]
