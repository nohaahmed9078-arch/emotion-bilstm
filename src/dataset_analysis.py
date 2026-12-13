"""Member 1: download the dataset, inspect it, and save the original splits."""
import json

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

from config import DATASET_NAME, RAW_DATA_DIR, REPORT_DIR, SPLITS


def download_and_analyze_dataset():
    dataset = load_dataset(DATASET_NAME)                 # 16,000 / 2,000 / 2,000
    class_names = dataset["train"].features["label"].names

    split_frames = {name: dataset[name].to_pandas() for name in SPLITS}

    print("Emotion labels:", class_names)
    print("\nSplit information:")
    for split_name, frame in split_frames.items():
        print(f"{split_name}: {frame.shape} | missing values: {int(frame.isna().sum().sum())} "
              f"| duplicate rows: {int(frame.duplicated().sum())}")

    train_frame = split_frames["train"]
    label_counts = train_frame["label"].map(lambda label: class_names[label]).value_counts()
    print("\nTraining label distribution:\n", label_counts)
    print("\nTraining examples:\n", train_frame.head())

    # Save the ORIGINAL splits untouched (no re-splitting, no row removal).
    for split_name, frame in split_frames.items():
        frame.to_csv(RAW_DATA_DIR / f"{split_name}.csv", index=False)
    with open(RAW_DATA_DIR / "class_names.json", "w", encoding="utf-8") as file:
        json.dump(class_names, file, ensure_ascii=False, indent=2)

    plt.figure(figsize=(8, 5))
    label_counts.reindex(class_names).plot(kind="bar")
    plt.title("Emotion distribution in the training split")
    plt.xlabel("Emotion")
    plt.ylabel("Number of examples")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "label_distribution.png", dpi=200)
    plt.show()
    plt.close()

    return split_frames, class_names


if __name__ == "__main__":
    plt.switch_backend("Agg")
    download_and_analyze_dataset()
