CELLS = [
("md", """# 03 - Nihai Eğitim, Kilitli Tahminler ve Bağımsız Test
Sıra: (1) nihai konfigürasyon `02_nested_cv.ipynb`'den okunur, (2) 3 farklı başlangıç seed'iyle (birincil seed dahil) geliştirme kümesinde eğitilir,
(3) test **etiketsiz** olasılıklar `test_predictions_locked.csv` dosyasına yazılıp **ayrı commit** yapılır, (4) yalnızca bundan sonra test etiketleri okunup metrikler hesaplanır.
Test sonuçlarına bakılarak model, eşik veya ön işleme değiştirilmez; en iyi test seed'i seçilmez."""),
("code", """import sys, time, warnings, subprocess
sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch
import ysa, plots
from ysa import *
warnings.filterwarnings("ignore")
seed_everything()
split = pd.read_csv(RESULTS / "dataset_split.csv")
dev_idx = split.loc[split.set == "development", "orig_index"].values
test_idx = split.loc[split.set == "test", "orig_index"].values
raw = load_raw()
X_all, y_all = prepare_xy(raw)
Xd, yd = X_all.iloc[dev_idx].reset_index(drop=True), y_all.iloc[dev_idx].reset_index(drop=True)
Xt = X_all.iloc[test_idx].reset_index(drop=True)          # yalnızca özellikler; test etiketi (y_test) henüz okunmuyor
fin = load_json(RESULTS / "final_hyperparameters.json"); cfg = fin["config"]
print("Nihai konfigürasyon:", fin["winner_method"], cfg["id"]); cfg"""),
("code", """init_seeds = {"seed_1 (birincil)": sub_seed("final_init_1"), "seed_2": sub_seed("final_init_2"), "seed_3": sub_seed("final_init_3")}
primary = "seed_1 (birincil)"
save_json({"declared_before_test_labels": True, "primary_model": "MLP " + cfg["id"], "primary_init_seed": init_seeds[primary],
           "init_seeds": init_seeds, "monitor_split_seed": sub_seed("final_monitor"), "threshold": THRESHOLD}, RESULTS / "final_declaration.json")
models, hists, infos = {}, [], {}
for name, s in init_seeds.items():
    pre, model, hist, info = fit_mlp_pipeline(Xd, yd, cfg, s, sub_seed("final_monitor"))
    models[name] = (pre, model); infos[name] = info
    hists += [{"seed": name, **h} for h in hist]
    torch.save(model.state_dict(), RESULTS / f"final_model_{name.split()[0]}.pt")
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
pd.DataFrame(hists).to_csv(RESULTS / "final_training_history.csv", index=False)
pd.DataFrame(infos).T.to_csv(RESULTS / "final_training_info.csv")"""),
("code", """# Saklanacak öğrenilmiş dönüşüm istatistikleri (birincil model)
pre, model = models[primary]
num = pre.named_transformers_["num"]
state = {"imputer_median": dict(zip(NUM_COLS, num.named_steps["imp"].statistics_.tolist())), "scaler": cfg["scaler"],
         "scaler_stats": {k: np.asarray(v).tolist() for k, v in vars(num.named_steps["scale"]).items() if k.endswith("_") and k != "n_features_in_" and isinstance(v, np.ndarray)},
         "clip_thresholds": ({"lo": num.named_steps["clip"].lo_.tolist(), "hi": num.named_steps["clip"].hi_.tolist()} if cfg["clip"] else None),
         "onehot_categories": {c: list(map(str, cat)) for c, cat in zip(CAT_COLS, pre.named_transformers_["cat"].categories_)},
         "n_features_after_prep": int(infos[primary]["n_features_after_prep"]), "n_trainable_params": int(infos[primary]["n_params"])}
fin.update({"final_training": {"architecture": cfg["hidden"], "optimizer": cfg["optimizer"], "scaler": cfg["scaler"], "clip": cfg["clip"],
            "imputer": "median (sayısal), unknown ayrı kategori", "init_seeds": init_seeds, "primary": primary,
            "best_epoch": {k: int(v["best_epoch"]) for k, v in infos.items()}, "preprocessing_state": state}})
save_json(fin, RESULTS / "final_hyperparameters.json")

# Referans modeller yalnızca geliştirme kümesinde eğitilir
refs, lr_pipe = reference_models(Xd, yd, Xt)
P = {n: mlp_predict(*models[n], Xt) for n in models}
locked = pd.DataFrame({"orig_index": test_idx})
for n in P:
    tag = n.split()[0]; locked[f"mlp_{tag}_proba"] = P[n]; locked[f"mlp_{tag}_pred"] = (P[n] >= THRESHOLD).astype(int)
locked["logreg_proba"] = refs["LogReg"]; locked["logreg_pred"] = (refs["LogReg"] >= THRESHOLD).astype(int)
locked["dummy_proba"] = refs["Dummy"]; locked["dummy_pred"] = (refs["Dummy"] >= THRESHOLD).astype(int)
locked.to_csv(RESULTS / "test_predictions_locked.csv", index=False)
print("Kilitli dosya sütunları (etiket yok):", list(locked.columns))"""),
("code", """rec = git_commit("Nihai konfigurasyon, kod surumu ve etiketsiz test tahminleri kilitlendi (test etiketleri okunmadan once)",
                 ["results/test_predictions_locked.csv", "results/final_hyperparameters.json", "results/final_declaration.json",
                  "results/final_selection_inner_cv.csv", "results/final_selection_summary.csv", "src", "tools", "*.ipynb", "README.md"])
rec"""),
("md", "## Bundan sonrası: test etiketleri okunur ve yalnızca ölçüm yapılır"),
("code", """y_test = y_all.iloc[test_idx].reset_index(drop=True)
rows = []
for n in P: rows.append({"model": f"MLP {cfg['id']} - {n}", **metrics(y_test, P[n])})
rows.append({"model": "LogisticRegression", **metrics(y_test, refs["LogReg"])})
rows.append({"model": "Dummy (prior)", **metrics(y_test, refs["Dummy"])})
allm = pd.DataFrame(rows); allm.to_csv(RESULTS / "test_metrics_all_models.csv", index=False)
mcols = ["AP", "ROC_AUC", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "Balanced_Accuracy"]
main = allm.iloc[[0, 3, 4]].reset_index(drop=True)
bs = {"MLP": bootstrap_ci(y_test, P[primary]), "LogReg": bootstrap_ci(y_test, refs["LogReg"])}
ci = pd.concat([d.assign(model=k) for k, d in bs.items()]); ci.to_csv(RESULTS / "test_bootstrap_ci.csv", index=False)
main.to_csv(RESULTS / "test_metrics.csv", index=False)
display(main.round(4)); display(ci.round(4))"""),
("code", """seed_df = allm.iloc[:3][["model"] + mcols].copy(); seed_df.to_csv(RESULTS / "seed_stability_results.csv", index=False)
ss = seed_df[mcols].agg(["mean", "std"]).T; ss.to_csv(RESULTS / "seed_stability_summary.csv")
display(seed_df.round(4)); display(ss.round(4))"""),
("code", """pm = main.iloc[0]; cm = np.array([[pm.TN, pm.FP], [pm.FN, pm.TP]]); lm = main.iloc[1]; cml = np.array([[lm.TN, lm.FP], [lm.FN, lm.TP]])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8)); plots.plot_confusion(axs[0], cm, f"MLP {cfg['id']} (birincil seed)"); plots.plot_confusion(axs[1], cml, "Logistic Regression")
fig.tight_layout(); fig.savefig(FIGS / "fig_test_confusion.png"); plt.show()
plots.plot_roc_pr(y_test, {f"MLP {cfg['id']}": P[primary], "Logistic Regression": refs["LogReg"], "Dummy": refs["Dummy"]}, FIGS / "fig_test_roc_pr.png")
from IPython.display import Image; Image(str(FIGS / "fig_test_roc_pr.png"))"""),
("code", """h = pd.DataFrame(hists); h = h[h.seed == primary]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(h.epoch, h.train_loss, label="Eğitim BCE"); ax[0].plot(h.epoch, h.monitor_loss, label="İzleme BCE")
ax[0].axvline(infos[primary]["best_epoch"], color="k", ls="--", lw=.8, label="En iyi epoch"); ax[0].set(xlabel="Epoch", ylabel="BCE kaybı", title="Eğitim ve erken durdurma izleme kaybı"); ax[0].legend()
ax[1].step(h.epoch, h.lr, where="post", color="#e45756"); ax[1].set_yscale("log"); ax[1].set(xlabel="Epoch", ylabel="Öğrenme oranı", title="Epoch bazında öğrenme oranı (scheduler)")
fig.tight_layout(); fig.savefig(FIGS / "fig_training_curves.png"); plt.show()
plots.draw_mlp(FIGS / "fig_mlp_architecture.png", infos[primary]["n_features_after_prep"], cfg["hidden"], cfg["activation"], infos[primary]["n_params"])
Image(str(FIGS / "fig_mlp_architecture.png"))"""),
("md", "## Hata analizi (birincil MLP, eşik 0.50)"),
("code", """pred = (P[primary] >= THRESHOLD).astype(int)
Xe = Xt.copy(); Xe["y"] = y_test.values; Xe["pred"] = pred
Xe["outcome"] = np.select([(pred == 1) & (Xe.y == 1), (pred == 1) & (Xe.y == 0), (pred == 0) & (Xe.y == 1)], ["TP", "FP", "FN"], "TN")
cnt = Xe.outcome.value_counts().reindex(["TP", "FP", "FN", "TN"]).fillna(0).astype(int).rename("n").to_frame(); cnt["yüzde"] = 100 * cnt.n / len(Xe)
cnt.to_csv(RESULTS / "test_error_counts.csv")
numc = ["age", "campaign", "previous", "emp.var.rate", "euribor3m", "nr.employed", "pdays_contacted_before"]
prof = Xe.groupby("outcome")[numc].mean().reindex(["TP", "FP", "FN", "TN"]); prof.to_csv(RESULTS / "test_error_numeric_profile.csv")
catp = pd.concat([pd.crosstab(Xe[c], Xe.outcome, normalize="index").mul(100).round(1).assign(özellik=c).reset_index().rename(columns={c: "kategori"}) for c in ["poutcome", "contact"]])
catp.to_csv(RESULTS / "test_error_categorical_profile.csv", index=False)
display(cnt.round(2)); display(prof.round(3)); display(catp)"""),
("code", """from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
brier = {"MLP": brier_score_loss(y_test, P[primary]), "LogReg": brier_score_loss(y_test, refs["LogReg"]), "Dummy": brier_score_loss(y_test, refs["Dummy"])}
save_json(brier, RESULTS / "test_brier.json")
fig, ax = plt.subplots(figsize=(4.5, 4))
for nme, p in (("MLP", P[primary]), ("LogReg", refs["LogReg"])):
    f, m = calibration_curve(y_test, p, n_bins=8, strategy="quantile"); ax.plot(m, f, "o-", label=nme)
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set(xlabel="Ortalama tahmin olasılığı", ylabel="Gerçek pozitif oranı", title="Kalibrasyon eğrisi (isteğe bağlı, betimsel)"); ax.legend()
fig.savefig(FIGS / "fig_test_calibration.png"); plt.show(); brier"""),
("code", """import platform, sklearn, matplotlib
env = {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
       "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__, "device": "CPU (torch.set_num_threads(1))",
       "cpu": platform.processor(), "base_seed": BASE_SEED}
save_json(env, RESULTS / "environment.json"); env"""),
]
