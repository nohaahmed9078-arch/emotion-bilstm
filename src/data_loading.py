from datasets import load_dataset


def load_data():
    # the dataset already comes split: 16000 / 2000 / 2000
    ds = load_dataset("dair-ai/emotion")
    class_names = ds["train"].features["label"].names
    splits = {"train": ds["train"].to_pandas(),
              "val": ds["validation"].to_pandas(),
              "test": ds["test"].to_pandas()}
    return splits, class_names
