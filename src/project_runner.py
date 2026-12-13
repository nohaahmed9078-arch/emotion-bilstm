"""Notebook orchestration: each member's section calls one function here.

The implementation remains in the member-owned modules in src/.
"""
import sys
from IPython.display import display
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

STATE = {}

def _require(*keys):
    missing = [key for key in keys if key not in STATE]
    if missing:
        raise RuntimeError(
            "Run the member sections in order. Missing: " + ", ".join(missing)
        )

def run_member(member_number):
    if member_number == 1:
        import data_loading
        import dataset_analysis
        splits, class_names = data_loading.load_data()
        STATE.update(splits=splits, class_names=class_names, n_classes=len(class_names))
        STATE["dataset_stats"] = dataset_analysis.analyze(splits, class_names)
        return

    if member_number == 2:
        _require("splits")
        import preprocessing
        print("Preprocessing examples (raw -> cleaned):")
        for text in STATE["splits"]["train"]["text"].head(3):
            print("raw:    ", text)
            print("clean:  ", preprocessing.clean(text, remove_stop=True))
            print()
        return

    if member_number == 3:
        _require("splits", "n_classes")
        import keras
        import text_processing
        import embedding
        from config import EMB_DIM
        embedding.download_fasttext()
        fasttext_vectors = embedding.load_fasttext(STATE["splits"])
        X, y, word_index, max_len = text_processing.make_sequences(
            STATE["splits"], remove_stop=True
        )
        D = {
            "Xtr": X["train"], "Xva": X["val"], "Xte": X["test"],
            "ytr": y["train"], "yva": y["val"], "yte": y["test"],
            "ytr_oh": keras.utils.to_categorical(y["train"], STATE["n_classes"]),
            "yva_oh": keras.utils.to_categorical(y["val"], STATE["n_classes"]),
            "word_index": word_index, "max_len": max_len,
            "vocab_size": len(word_index) + 1,
            "emb": embedding.build_embedding_matrix(word_index, fasttext_vectors, EMB_DIM),
        }
        STATE["D"] = D
        print(f"Vocabulary: {D['vocab_size']:,} | max length: {max_len}")
        print("Train / validation / test:", D["Xtr"].shape, D["Xva"].shape, D["Xte"].shape)
        return

    if member_number == 4:
        _require("D", "n_classes")
        import model
        from config import PAPER_CFG
        model.build_bilstm(PAPER_CFG, STATE["D"], STATE["n_classes"]).summary()
        return

    if member_number == 5:
        _require("D", "n_classes")
        import model
        import train
        import evaluation
        from config import PAPER_CFG, SEED
        STATE["paper_result"] = train.run_final(
            "paper", PAPER_CFG, SEED, STATE["D"], model.build_bilstm, STATE["n_classes"]
        )
        evaluation.plot_curves(STATE["paper_result"]["hist"], "Paper BiLSTM")
        return

    if member_number == 6:
        _require("D", "n_classes", "paper_result")
        import baseline
        import train
        import evaluation
        from config import BASELINE_CFG, SEED
        STATE["baseline_result"] = train.run_final(
            "baseline", BASELINE_CFG, SEED, STATE["D"], baseline.build_baseline,
            STATE["n_classes"]
        )
        evaluation.plot_curves(STATE["baseline_result"]["hist"], "Baseline LSTM")
        return

    if member_number == 7:
        _require("D", "n_classes", "paper_result", "baseline_result")
        import evaluation

        # Match the original notebook: evaluate the two models trained once with SEED=42.
        # Do not launch additional training runs or aggregate extra random seeds here.
        evaluation.report(STATE["paper_result"], "Paper BiLSTM", STATE["class_names"])
        evaluation.report(STATE["baseline_result"], "Baseline LSTM", STATE["class_names"])
        display(evaluation.comparison_table(
            STATE["paper_result"], STATE["baseline_result"]
        ))
        print("Integration check: all seven member sections completed.")
        return

    raise ValueError("member_number must be between 1 and 7")

def launch_demo():
    """Launch the separate Gradio app implemented in src/demo.py."""
    _require("paper_result", "baseline_result", "D", "class_names")
    import demo
    return demo.launch_demo(
        STATE["paper_result"],
        STATE["baseline_result"],
        STATE["class_names"],
        share=True,
    )
