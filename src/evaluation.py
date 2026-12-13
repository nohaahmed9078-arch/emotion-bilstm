import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# numbers reported in the paper
PAPER_ROWS = [
    {"model": "PAPER: Saputri LR + FastText (Indonesian)", "accuracy %": 62.49},
    {"model": "PAPER: Saputri LR + dense features (Indonesian)", "accuracy %": 69.73},
    {"model": "PAPER: BiLSTM + FastText, tuned (10-fold CV val acc)", "accuracy %": 70.83,
     "macro P %": 76, "macro R %": 75, "macro F1 %": 75},
]


def plot_curves(h, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, k in zip(ax, ["accuracy", "loss"]):
        a.plot(h[k], label="train")
        a.plot(h["val_" + k], label="validation")
        a.set_title(f"{title} - {k}")
        a.set_xlabel("epoch")
        a.legend()
    plt.tight_layout()
    plt.show()


def report(R, title, class_names):
    y, p = R["D"]["yte"], R["y_pred"]
    print(f"===== {title} | test accuracy = {R['test_acc']:.4f} =====")
    print(classification_report(y, p, target_names=class_names, digits=4))
    cm = confusion_matrix(y, p, normalize="true")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title + " - confusion matrix")
    plt.show()


def summarize(final, names, seeds):
    rows = []
    for n in names:
        rs = [final[(n, s)] for s in seeds if (n, s) in final]
        rows.append({"model": n, "runs": len(rs),
                     "val acc % (mean)": 100 * np.mean([r["val_acc"] for r in rs]),
                     "test acc % (mean)": 100 * np.mean([r["test_acc"] for r in rs]),
                     "test acc % (std)": 100 * np.std([r["test_acc"] for r in rs]),
                     "macro-F1 % (mean)": 100 * np.mean([r["macro_f1"] for r in rs])})
    return pd.DataFrame(rows).round(2)


def comparison_table(R_paper, R_base):
    mine = [{"model": f"OURS: {n} (test)", "accuracy %": 100 * R["test_acc"],
             "macro P %": 100 * R["macro_p"], "macro R %": 100 * R["macro_r"],
             "macro F1 %": 100 * R["macro_f1"]}
            for n, R in [("baseline LSTM", R_base), ("paper BiLSTM", R_paper)]]
    return pd.concat([pd.DataFrame(PAPER_ROWS), pd.DataFrame(mine)], ignore_index=True).round(2)
