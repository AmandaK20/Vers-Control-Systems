# Classification part: 9 classifiers x 2 tasks (fraud, late delivery)
# Uses the team's shared preprocessing (src/preprocessing.py), which already
# imputes, scales numeric columns and one-hot encodes (sparse output).
#
# Run from the repo root:   python3 src/classification_models.py
# Metrics: accuracy, recall, F1. Results -> results/classification_results.csv

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save charts without opening windows
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocessing import load_and_prepare_base, get_task_splits, SEED

TASKS = ["fraud", "late_delivery"]         # must match the names in preprocessing.py
DENSE_ONLY = {"Gaussian NB", "LDA"}        # these two cannot take sparse input
SLOW_SUBSAMPLE = 20000                     # SVM and kNN train on a subsample
DENSE_SUBSAMPLE = 20000                    # GNB and LDA train on a dense subsample
PREDICT_CHUNK = 10000                      # predict dense models in chunks (memory)
os.makedirs("results", exist_ok=True)


def get_models(pos_weight):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LDA": LinearDiscriminantAnalysis(),
        "Gaussian NB": GaussianNB(),
        "SVM": SVC(class_weight="balanced"),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                class_weight="balanced",
                                                random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, n_jobs=-1,
                                            class_weight="balanced",
                                            random_state=SEED),
        "XGBoost": XGBClassifier(eval_metric="logloss", scale_pos_weight=pos_weight,
                                 n_jobs=-1, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced",
                                                random_state=SEED),
    }


def to_dense(M):
    return M.toarray() if sparse.issparse(M) else np.asarray(M)


def predict_dense_in_chunks(model, X):
    out = []
    for start in range(0, X.shape[0], PREDICT_CHUNK):
        out.append(model.predict(to_dense(X[start:start + PREDICT_CHUNK])))
    return np.concatenate(out)


def run_task(df, task):
    Xtr, Xte, ytr, yte = get_task_splits(df, task)
    if sparse.issparse(Xtr):
        Xtr, Xte = Xtr.tocsr(), Xte.tocsr()
    ytr = pd.Series(np.asarray(ytr)).reset_index(drop=True)
    yte = pd.Series(np.asarray(yte)).reset_index(drop=True)
    print(f"\n[{task}] train {Xtr.shape}, test {Xte.shape}, "
          f"positive rate {ytr.mean():.4f}")

    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    rows, preds = [], {}
    for name, model in get_models(pos_weight).items():
        t0 = time.time()
        rs = np.random.RandomState(SEED)
        if name in ("SVM", "kNN"):
            idx = rs.choice(Xtr.shape[0], min(SLOW_SUBSAMPLE, Xtr.shape[0]), replace=False)
            model.fit(Xtr[idx], ytr.iloc[idx])
            p = model.predict(Xte)
        elif name in DENSE_ONLY:
            idx = rs.choice(Xtr.shape[0], min(DENSE_SUBSAMPLE, Xtr.shape[0]), replace=False)
            model.fit(to_dense(Xtr[idx]), ytr.iloc[idx])
            p = predict_dense_in_chunks(model, Xte)
        else:
            model.fit(Xtr, ytr)
            p = model.predict(Xte)
        preds[name] = p
        rows.append({"task": task, "model": name,
                     "accuracy": accuracy_score(yte, p),
                     "recall": recall_score(yte, p),
                     "f1": f1_score(yte, p),
                     "train_time_s": round(time.time() - t0, 1)})
        print(f"{task:14s} {name:20s} F1={rows[-1]['f1']:.3f} "
              f"({rows[-1]['train_time_s']}s)")
    return pd.DataFrame(rows), preds, yte


def main():
    df = load_and_prepare_base()
    all_res, all_preds, all_y = [], {}, {}
    for task in TASKS:
        res, preds, yte = run_task(df, task)
        all_res.append(res)
        all_preds[task], all_y[task] = preds, yte

    results = pd.concat(all_res, ignore_index=True)
    results.to_csv("results/classification_results.csv", index=False)
    print("\n", results.round(4).to_string(index=False))

    for task in TASKS:
        sub = results[results["task"] == task].set_index("model")[["accuracy", "recall", "f1"]]
        sub.plot(kind="bar", figsize=(10, 5))
        plt.title(f"Classifier comparison: {task}")
        plt.ylabel("Score"); plt.ylim(0, 1.05)
        plt.xticks(rotation=45, ha="right"); plt.tight_layout()
        plt.savefig(f"results/classification_{task}.png", dpi=150)
        plt.close()

        best = sub["f1"].idxmax()
        ConfusionMatrixDisplay(confusion_matrix(all_y[task], all_preds[task][best])).plot(cmap="Blues")
        plt.title(f"{task}: {best}")
        plt.savefig(f"results/confusion_{task}.png", dpi=150)
        plt.close()
    print("\nSaved results/classification_results.csv and charts.")


if __name__ == "__main__":
    main()
