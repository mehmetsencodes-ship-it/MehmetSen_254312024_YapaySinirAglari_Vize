"""Yapay Sinir Ağları - Vize Projesi: ortak yardımcı kodlar.

Bu modül veri okuma, seed türetme, kat içi ön işleme, PyTorch MLP eğitimi,
metrikler ve aday konfigürasyon üretimini içerir. Deney akışı (bölme, nested CV,
nihai test) not defterlerinde açıkça yazılmıştır.
"""
import hashlib
import io
import json
import random
import subprocess
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

STUDENT_NO = "254312024"
BASE_SEED = int(STUDENT_NO[-5:]) + 2026  # 12024 + 2026 = 14050
MAX_EPOCHS, PATIENCE, MONITOR_FRAC = 150, 15, 0.15
SCHED_FACTOR, SCHED_PATIENCE, MIN_LR = 0.5, 5, 1e-5
THRESHOLD = 0.50

NUM_COLS = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m",
            "nr.employed"]
BIN_COLS = ["pdays_contacted_before"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
CSV_NAME = "bank-additional.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def project_root():
    p = Path.cwd().resolve()
    for q in [p, *p.parents]:
        if (q / "src" / "ysa.py").exists():
            return q
    raise RuntimeError("Proje kökü bulunamadı; not defterini proje klasöründen çalıştırın.")


ROOT = project_root()
DATA, CONFIGS, RESULTS, FIGS = ROOT / "data", ROOT / "configs", ROOT / "results", ROOT / "figures"
for _p in (DATA, CONFIGS, RESULTS, FIGS):
    _p.mkdir(exist_ok=True)


def sub_seed(name):
    """Temel seed ve ada bağlı deterministik alt seed."""
    h = hashlib.sha256(f"{BASE_SEED}|{name}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def seed_everything():
    random.seed(sub_seed("python"))
    np.random.seed(sub_seed("numpy"))
    torch.manual_seed(sub_seed("torch"))
    torch.set_num_threads(1)


def seed_table():
    names = ["python", "numpy", "torch", "split", "outer_cv", "inner_cv", "random_search", "final_monitor",
             "final_init_1", "final_init_2", "final_init_3", "bootstrap"]
    return pd.DataFrame({"ad": ["base_seed"] + names, "deger": [BASE_SEED] + [sub_seed(n) for n in names]})


def ensure_data():
    f = DATA / CSV_NAME
    if not f.exists():
        raw = urllib.request.urlopen(UCI_URL).read()
        outer = zipfile.ZipFile(io.BytesIO(raw))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
        f.write_bytes(inner.read("bank-additional/" + CSV_NAME))
    return f


def load_raw():
    """Ham dosyayı olduğu gibi okur (duration dahil). Satır indeksi orijinal satır numarasıdır."""
    return pd.read_csv(ensure_data(), sep=";")


def prepare_xy(raw):
    """duration çıkarılır; y: yes=1, no=0; pdays=999 için durum bayrağı eklenir (durumsuz dönüşüm)."""
    y = (raw["y"] == "yes").astype(int)
    X = raw.drop(columns=["y", "duration"]).copy()
    X["pdays_contacted_before"] = (X["pdays"] != 999).astype(int)
    X["pdays"] = X["pdays"].replace(999, np.nan)
    return X, y


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Alt/üst yüzdelikleri yalnızca fit verisinde öğrenip kırpar."""

    def __init__(self, lower=1, upper=99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = np.nanpercentile(X, self.lower, axis=0), np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def make_preprocessor(scaler="standard", clip=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if clip:
        steps.append(("clip", QuantileClipper()))
    steps.append(("scale", SCALERS[scaler]()))
    return ColumnTransformer([
        ("num", Pipeline(steps), NUM_COLS),
        ("bin", "passthrough", BIN_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


class MLP(nn.Module):
    def __init__(self, n_in, hidden, activation="relu", dropout=0.0):
        super().__init__()
        act = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), act()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_optimizer(params, cfg):
    o, lr, wd = cfg["optimizer"], cfg["lr"], cfg["weight_decay"]
    if o == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=cfg.get("momentum", 0.9), weight_decay=wd)
    return {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[o](params, lr=lr, weight_decay=wd)


def _bce_eval(model, X, y):
    model.eval()
    with torch.no_grad():
        return nn.functional.binary_cross_entropy_with_logits(model(X), y).item()


def train_mlp(Xfit, yfit, Xmon, ymon, cfg, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """MLP eğitim döngüsü: BCEWithLogitsLoss, erken durdurma ve ReduceLROnPlateau izleme kümesi BCE kaybıyla yönetilir."""
    torch.manual_seed(seed)
    Xf, yf = torch.tensor(Xfit, dtype=torch.float32), torch.tensor(np.asarray(yfit), dtype=torch.float32)
    Xm, ym = torch.tensor(Xmon, dtype=torch.float32), torch.tensor(np.asarray(ymon), dtype=torch.float32)
    model = MLP(Xf.shape[1], cfg["hidden"], cfg["activation"], cfg["dropout"])
    opt = make_optimizer(model.parameters(), cfg)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE,
                                                        min_lr=MIN_LR) if cfg["scheduler"] else None)
    lossf, gen, bs, n = nn.BCEWithLogitsLoss(), torch.Generator().manual_seed(seed), cfg["batch_size"], len(Xf)
    best, best_ep, best_state, bad, hist, nan_flag = np.inf, 0, None, 0, [], False
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm, tot = torch.randperm(n, generator=gen), 0.0
        lr_now = opt.param_groups[0]["lr"]
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xf[idx]), yf[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        val = _bce_eval(model, Xm, ym)
        hist.append({"epoch": ep, "train_loss": tot / n, "monitor_loss": val, "lr": lr_now})
        if not np.isfinite(val):
            nan_flag = True
            break
        if sched is not None:
            sched.step(val)
        if val < best:
            best, best_ep, bad = val, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_ep, "stop_epoch": hist[-1]["epoch"], "hit_max_epochs": hist[-1]["epoch"] >= max_epochs,
            "nan_loss": nan_flag, "best_monitor_loss": best, "train_time_s": time.perf_counter() - t0,
            "n_params": count_params(model)}
    return model, hist, info


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def fit_mlp_pipeline(Xtr, ytr, cfg, init_seed, monitor_seed, max_epochs=MAX_EPOCHS):
    """Eğitim kümesini fit/monitor (%85/%15, stratified) olarak ayırır; ön işleme yalnızca fit bölümünde öğrenilir."""
    ytr = np.asarray(ytr)
    ifit, imon = train_test_split(np.arange(len(Xtr)), test_size=MONITOR_FRAC, stratify=ytr, random_state=monitor_seed)
    pre = make_preprocessor(cfg["scaler"], cfg["clip"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Xf = pre.fit_transform(Xtr.iloc[ifit])
        Xm = pre.transform(Xtr.iloc[imon])
        model, hist, info = train_mlp(Xf, ytr[ifit], Xm, ytr[imon], cfg, init_seed, max_epochs)
    info["n_warnings"] = len(w)
    info["n_features_after_prep"] = Xf.shape[1]
    return pre, model, hist, info


def mlp_predict(pre, model, X):
    return predict_proba(model, pre.transform(X))


def metrics(y, proba, thr=THRESHOLD):
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AP": average_precision_score(y, proba), "ROC_AUC": roc_auc_score(y, proba),
            "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Sensitivity": recall_score(y, pred, zero_division=0), "Specificity": tn / (tn + fp),
            "F1": f1_score(y, pred, zero_division=0), "Balanced_Accuracy": balanced_accuracy_score(y, pred),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def bootstrap_ci(y, proba, n_boot=2000, seed=None, thr=THRESHOLD):
    y, proba = np.asarray(y), np.asarray(proba)
    rng, out, n = np.random.RandomState(sub_seed("bootstrap") if seed is None else seed), [], len(y)
    while len(out) < n_boot:
        i = rng.randint(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        pr = (proba[i] >= thr).astype(int)
        out.append((roc_auc_score(y[i], proba[i]), average_precision_score(y[i], proba[i]),
                    f1_score(y[i], pr, zero_division=0)))
    a = np.array(out)
    return pd.DataFrame({"metric": ["ROC_AUC", "AP", "F1"], "ci_low": np.percentile(a, 2.5, axis=0),
                         "ci_high": np.percentile(a, 97.5, axis=0), "boot_mean": a.mean(axis=0), "n_boot": n_boot})


def reference_models(Xtr, ytr, Xev):
    """Dummy (prior) ve Logistic Regression referanslarını eğitim kümesinde eğitip değerlendirme kümesi olasılıklarını döndürür."""
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    out = {}
    d = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    out["Dummy"] = d.predict_proba(Xev)[:, 1]
    pipe = Pipeline([("prep", make_preprocessor("standard", False)),
                     ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=sub_seed("torch")))])
    pipe.fit(Xtr, ytr)
    out["LogReg"] = pipe.predict_proba(Xev)[:, 1]
    return out, pipe


def _cfg(id_, opt, hidden, scaler, lr, wd, sched=True, bs=64, act="relu", drop=0.0, clip=False, note=""):
    return {"id": id_, "optimizer": opt, "hidden": list(hidden), "activation": act, "lr": lr, "weight_decay": wd,
            "batch_size": bs, "scaler": scaler, "dropout": drop, "clip": clip, "scheduler": sched,
            "momentum": 0.9 if opt == "sgd" else None, "note": note}


def manual_candidates():
    return [
        _cfg("M1", "adamw", (32,), "standard", 1e-3, 1e-4, note="Temel konfigürasyon"),
        _cfg("M2", "adam", (32,), "standard", 1e-3, 1e-4, note="Optimizer: Adam"),
        _cfg("M3", "sgd", (32,), "standard", 1e-3, 1e-4, note="Optimizer: SGD+Momentum(0.9)"),
        _cfg("M4", "adamw", (32,), "minmax", 1e-3, 1e-4, note="Ölçekleme: MinMaxScaler"),
        _cfg("M5", "adamw", (64, 32), "standard", 1e-3, 1e-4, note="Mimari: (64,32)"),
        _cfg("M6", "adamw", (32,), "standard", 1e-3, 1e-4, sched=False, note="Scheduler kapalı"),
    ]


SEARCH_SPACE = {
    "optimizer": ["sgd", "adam", "adamw"], "n_per_optimizer": 2,
    "hidden": [[16], [32], [64], [64, 32], [128, 64]], "activation": ["relu", "tanh"],
    "lr_range": {"sgd": [1e-3, 1e-1], "adam": [1e-4, 1e-2], "adamw": [1e-4, 1e-2]},
    "lr_sampling": "log-uniform", "weight_decay": [0, 1e-5, 1e-4, 1e-3], "batch_size": [32, 64, 128],
    "scaler": ["standard", "minmax", "robust"], "dropout": [0.0, 0.2], "clip": [False, True],
}


def random_candidates(seed=None):
    rng = np.random.RandomState(sub_seed("random_search") if seed is None else seed)
    S, out, k = SEARCH_SPACE, [], 1
    for opt in S["optimizer"]:
        for _ in range(S["n_per_optimizer"]):
            lo, hi = S["lr_range"][opt]
            lr = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            out.append(_cfg(f"R{k}", opt, S["hidden"][rng.randint(len(S["hidden"]))], S["scaler"][rng.randint(3)],
                            lr, S["weight_decay"][rng.randint(4)], True, S["batch_size"][rng.randint(3)],
                            S["activation"][rng.randint(2)], S["dropout"][rng.randint(2)],
                            bool(S["clip"][rng.randint(2)]), "Random Search"))
            k += 1
    return out


def cfg_row(c):
    return {"id": c["id"], "optimizer": c["optimizer"], "hidden": "x".join(map(str, c["hidden"])),
            "activation": c["activation"], "lr": c["lr"], "weight_decay": c["weight_decay"],
            "batch_size": c["batch_size"], "scaler": c["scaler"], "dropout": c["dropout"], "clip": c["clip"],
            "scheduler": c["scheduler"]}


def git(*args):
    exe = "git"
    for p in (r"C:\Program Files\Git\cmd\git.exe",):
        if Path(p).exists():
            exe = p
    r = subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return r.returncode, (r.stdout + r.stderr).strip()


def git_commit(message, paths):
    """Dosyaları ayrı bir commit olarak kaydeder; commit bilgisini results/commit_log.json içine ekler."""
    log_f = RESULTS / "commit_log.json"
    if git("rev-parse", "--is-inside-work-tree")[0] != 0:
        git("init")
    git("add", "--", *paths)
    rc, out = git("-c", "user.name=Ogrenci " + STUDENT_NO, "-c", "user.email=" + STUDENT_NO + "@example.local",
                  "commit", "-m", message)
    rc2, h = git("rev-parse", "HEAD")
    rec = {"message": message, "files": paths, "commit": h if rc2 == 0 else None,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "git_output": out[:300]}
    log = json.loads(log_f.read_text(encoding="utf-8")) if log_f.exists() else []
    log.append(rec)
    log_f.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
