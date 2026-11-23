CELLS = [
("md", """# 02 - Nested CV: Manuel (M1-M6) ve Otomatik (R1-R6) Arama
Üç katlı dış CV; her dış eğitim kümesinde üç katlı iç CV ile 6 manuel + 6 otomatik aday **aynı iç katlarda** değerlendirilir.
Seçim ölçütü iç CV ortalama **Average Precision (AP)**'dir. Dış değerlendirme kümesi yalnızca seçilen adayların bir kez ölçülmesi içindir.
Eğitim kontrolü (erken durdurma + ReduceLROnPlateau) iç eğitimden ayrılan %15'lik izleme kümesinin BCE kaybıyla yürür; iç doğrulama katı yalnızca AP için kullanılır.
Bağımsız test bu defterde **hiç okunmaz**."""),
("code", """import sys, time, warnings
sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import StratifiedKFold
import ysa, plots
from ysa import *
warnings.filterwarnings("ignore")
seed_everything()
split = pd.read_csv(RESULTS / "dataset_split.csv")
dev_idx = split.loc[split.set == "development", "orig_index"].values
raw = load_raw()
X_all, y_all = prepare_xy(raw)
Xd, yd = X_all.iloc[dev_idx].reset_index(drop=True), y_all.iloc[dev_idx].reset_index(drop=True)   # test satırları yüklenmez
manual, rnd = load_json(CONFIGS / "manual_candidates.json"), load_json(CONFIGS / "random_candidates.json")
cands = [("Manual", c) for c in manual] + [("Random", c) for c in rnd]
print("Geliştirme:", Xd.shape, "| pozitif oran:", round(yd.mean(), 4), "| aday sayısı:", len(cands))
pd.DataFrame([cfg_row(c) for _, c in cands])"""),
("md", """## Dış ve iç CV döngüsü
Her eğitimde: iç eğitim -> fit (%85) / izleme (%15) ayrımı, ön işleme (`ColumnTransformer`) **yalnızca fit bölümünde fit edilir**, iç doğrulama katına sadece `transform` uygulanır.
Başlangıç ağırlığı ve izleme bölmesi seed'i, adaylar arasında adil olması için aynı (dış kat, iç kat) çifti için aynıdır."""),
("code", """outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=sub_seed("outer_cv"))
inner_rows, hist_rows, outer_rows, sel_rows = [], [], [], []
T0 = time.time()
for k, (o_tr, o_ev) in enumerate(outer.split(Xd, yd), 1):
    Xo, yo = Xd.iloc[o_tr].reset_index(drop=True), yd.iloc[o_tr].reset_index(drop=True)
    Xe, ye = Xd.iloc[o_ev].reset_index(drop=True), yd.iloc[o_ev].reset_index(drop=True)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=sub_seed(f"inner_cv_{k}"))
    for j, (i_tr, i_va) in enumerate(inner.split(Xo, yo), 1):
        Xi, yi = Xo.iloc[i_tr].reset_index(drop=True), yo.iloc[i_tr].reset_index(drop=True)
        Xv, yv = Xo.iloc[i_va], yo.iloc[i_va]
        for method, c in cands:
            pre, model, hist, info = fit_mlp_pipeline(Xi, yi, c, sub_seed(f"init_o{k}_i{j}"), sub_seed(f"monitor_o{k}_i{j}"))
            m = metrics(yv, mlp_predict(pre, model, Xv))
            inner_rows.append({"outer_fold": k, "inner_fold": j, "method": method, "id": c["id"], **m, **info})
            hist_rows += [{"stage": "inner_cv", "outer_fold": k, "inner_fold": j, "id": c["id"], **h} for h in hist]
    print(f"Dış kat {k}: iç CV tamamlandı ({time.time() - T0:.0f} sn)")
    inner_df_k = pd.DataFrame([r for r in inner_rows if r["outer_fold"] == k])
    for method, pool in (("Manual", manual), ("Random", rnd)):
        agg = inner_df_k[inner_df_k.method == method].groupby("id").AP.mean()
        best_id = agg.idxmax()    # eşitlikte ilk (düşük numaralı) aday
        c = next(x for x in pool if x["id"] == best_id)
        pre, model, hist, info = fit_mlp_pipeline(Xo, yo, c, sub_seed(f"init_outer_o{k}"), sub_seed(f"monitor_outer_o{k}"))
        m = metrics(ye, mlp_predict(pre, model, Xe))
        outer_rows.append({"outer_fold": k, "method": method, "selected_id": best_id, "inner_AP_of_selected": agg.max(), **m, **info})
        hist_rows += [{"stage": "outer_retrain", "outer_fold": k, "inner_fold": 0, "id": best_id, **h} for h in hist]
    t0 = time.perf_counter()
    refs, _ = reference_models(Xo, yo, Xe)
    for name, p in refs.items():
        outer_rows.append({"outer_fold": k, "method": name, "selected_id": name, **metrics(ye, p), "train_time_s": np.nan})
inner_df, outer_df = pd.DataFrame(inner_rows), pd.DataFrame(outer_rows)
inner_df.to_csv(RESULTS / "inner_cv_runs.csv", index=False)
outer_df.to_csv(RESULTS / "outer_cv_results.csv", index=False)
pd.DataFrame(hist_rows).to_csv(RESULTS / "training_histories.csv", index=False)
print("Toplam iç CV eğitimi:", len(inner_df), "| dış yeniden eğitim + referans satırı:", len(outer_df), f"| süre {time.time() - T0:.0f} sn")"""),
("md", "## İç CV sonuçları: M1-M6 ve R1-R6 (3 dış kat x 3 iç kat = 9 eğitimin ortalama AP ± SD'si)"),
("code", """def agg_table(df, pool, method):
    g = df[df.method == method].groupby("id")
    t = pd.DataFrame({"mean_AP": g.AP.mean(), "sd_AP": g.AP.std(), "mean_ROC_AUC": g.ROC_AUC.mean(), "mean_time_s": g.train_time_s.mean(),
                      "mean_best_epoch": g.best_epoch.mean(), "mean_stop_epoch": g.stop_epoch.mean(),
                      "n_hit_max_epochs": g.hit_max_epochs.sum(), "n_warnings": g.n_warnings.sum(), "n_params": g.n_params.first(), "n": g.AP.size()})
    return pd.DataFrame([cfg_row(c) for c in pool]).set_index("id").join(t).reset_index()
man_t, rnd_t = agg_table(inner_df, manual, "Manual"), agg_table(inner_df, rnd, "Random")
man_t.to_csv(RESULTS / "manual_search_results.csv", index=False); rnd_t.to_csv(RESULTS / "random_search_results.csv", index=False)
by_outer = inner_df.groupby(["outer_fold", "method", "id"]).agg(mean_AP=("AP", "mean"), sd_AP=("AP", "std")).reset_index()
by_outer.to_csv(RESULTS / "inner_cv_by_outer.csv", index=False)
display(man_t.round(4)); display(rnd_t.round(4))"""),
("code", """opt_time = inner_df.merge(pd.DataFrame([cfg_row(c) for _, c in cands])[["id", "optimizer"]], on="id").groupby(["method", "optimizer"]).agg(
    n_egitim=("AP", "size"), ort_sure_s=("train_time_s", "mean"), toplam_sure_s=("train_time_s", "sum"), ort_AP=("AP", "mean"),
    ort_best_epoch=("best_epoch", "mean"), max_epoch_a_ulasan=("hit_max_epochs", "sum")).reset_index()
opt_time.to_csv(RESULTS / "optimizer_time_summary.csv", index=False); opt_time.round(3)"""),
("md", "## Dış CV sonuçları (her dış kat ve ortalama ± örnek SD, n = 3)"),
("code", """cols = ["AP", "ROC_AUC", "F1", "Sensitivity", "Specificity", "Balanced_Accuracy", "Accuracy", "Precision"]
display(outer_df[["outer_fold", "method", "selected_id"] + cols].round(4))
summ = outer_df.groupby("method")[cols].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.loc[["Manual", "Random", "LogReg", "Dummy"]]
summ.to_csv(RESULTS / "outer_cv_summary.csv")
fmt = pd.DataFrame({c: [f"{summ.loc[m, c + '_mean']:.3f} ± {summ.loc[m, c + '_std']:.3f}" for m in summ.index] for c in cols}, index=summ.index)
fmt.to_csv(RESULTS / "outer_cv_summary_formatted.csv"); fmt"""),
("code", """fig, axs = plt.subplots(1, 3, figsize=(17, 4.3))
allc = pd.concat([man_t, rnd_t]); allc["method"] = ["Manuel"] * 6 + ["Otomatik"] * 6
axs[0].bar(allc.id, allc.mean_AP, yerr=allc.sd_AP, capsize=3, color=["#4c78a8"] * 6 + ["#f58518"] * 6)
axs[0].set(ylabel="İç CV ortalama AP (± SD, n=9)", title="Aday bazında iç CV AP"); axs[0].set_ylim(allc.mean_AP.min() * .9, allc.mean_AP.max() * 1.08)
bo = by_outer.pivot_table(index="id", columns="outer_fold", values="mean_AP").reindex(allc.id)
sns.heatmap(bo, annot=True, fmt=".3f", cmap="viridis", ax=axs[1], cbar=False); axs[1].set_title("Dış kat bazında iç CV AP"); axs[1].set_xlabel("Dış kat")
w = outer_df.pivot(index="outer_fold", columns="method", values="AP")[["Manual", "Random", "LogReg", "Dummy"]]
w.plot.bar(ax=axs[2], rot=0); axs[2].set(ylabel="Dış değerlendirme AP", xlabel="Dış kat", title="Dış CV: yöntemler ve referanslar")
fig.tight_layout(); fig.savefig(FIGS / "fig_search_comparison.png"); plt.show()"""),
("md", """## Nihai yöntem seçimi: tüm geliştirme kümesinde yeni iç CV
Her iki arama yeniden, tüm geliştirme kümesinde 3 iç kat x 12 aday = **36 eğitim** ile çalıştırılır. Her yöntemin en iyi iç CV ortalama AP'li adayı bulunur; ikisinden en yüksek ortalama AP'ye sahip olan nihai konfigürasyondur (kural önceden tanımlıdır). Dış CV sonuçları bu seçimde kullanılmaz."""),
("code", """final_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=sub_seed("inner_cv_final"))
fin_rows = []
for j, (a, b) in enumerate(final_cv.split(Xd, yd), 1):
    Xi, yi = Xd.iloc[a].reset_index(drop=True), yd.iloc[a].reset_index(drop=True)
    for method, c in cands:
        pre, model, hist, info = fit_mlp_pipeline(Xi, yi, c, sub_seed(f"init_final_i{j}"), sub_seed(f"monitor_final_i{j}"))
        fin_rows.append({"inner_fold": j, "method": method, "id": c["id"], **metrics(yd.iloc[b], mlp_predict(pre, model, Xd.iloc[b])), **info})
fin_df = pd.DataFrame(fin_rows); fin_df.to_csv(RESULTS / "final_selection_inner_cv.csv", index=False)
fin_t = fin_df.groupby(["method", "id"]).agg(mean_AP=("AP", "mean"), sd_AP=("AP", "std"), mean_time_s=("train_time_s", "mean"),
                                           mean_best_epoch=("best_epoch", "mean")).reset_index()
fin_t.to_csv(RESULTS / "final_selection_summary.csv", index=False)
best = fin_t.loc[fin_t.groupby("method").mean_AP.idxmax()]
winner = best.loc[best.mean_AP.idxmax()]
pool = {c["id"]: c for _, c in cands}
final_cfg = pool[winner["id"]]
save_json({"selection_rule": "Tüm geliştirme kümesinde 3 katlı iç CV; en yüksek ortalama AP", "winner_method": winner["method"],
           "winner_id": winner["id"], "winner_inner_AP_mean": float(winner.mean_AP), "winner_inner_AP_sd": float(winner.sd_AP),
           "best_manual": best[best.method == "Manual"].iloc[0][["id", "mean_AP", "sd_AP"]].to_dict(),
           "best_random": best[best.method == "Random"].iloc[0][["id", "mean_AP", "sd_AP"]].to_dict(),
           "config": final_cfg, "threshold": THRESHOLD, "max_epochs": MAX_EPOCHS}, RESULTS / "final_hyperparameters.json")
display(fin_t.round(4)); print("Seçilen:", winner["method"], winner["id"], "| iç CV AP =", round(winner.mean_AP, 4)); final_cfg"""),
]
