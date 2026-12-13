# Emotion Classification of English Tweets with a Single-Layer BiLSTM

Re-implementation of the BiLSTM model from:

> Glenn, A., LaCasse, P., & Cox, B. (2023). *Emotion classification of Indonesian Tweets using Bidirectional LSTM.* Neural Computing and Applications, 35, 9567–9578. https://doi.org/10.1007/s00521-022-08186-1

The paper classifies 4,401 Indonesian tweets into 5 emotions. We apply the same model to a different dataset of the same task: English tweets labelled with 6 emotions.

## New dataset

**dair-ai/emotion**: https://huggingface.co/datasets/dair-ai/emotion

| Split | Tweets |
|---|---|
| Train | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |

Classes: sadness, joy, love, anger, fear, surprise. The data is downloaded with the `datasets` library and saved as CSV files in `data/raw/`.

## Model

```
Input (max_len)
→ FastText embedding (300-d, trainable)
→ SpatialDropout1D (0.2)
→ Bidirectional LSTM (512 units per direction, dropout 0.2, recurrent dropout 0.2) → output 1024
→ GlobalMaxPooling1D
→ Dense 512 (ReLU) → Dropout 0.5
→ Dense 256 (ReLU) → Dropout 0.5
→ Dense 6 (softmax)
Optimizer: RMSprop (lr 0.001, rho 0.9) · Loss: categorical cross-entropy · Batch 64 · 20 epochs
```

Baseline (from the course): Embedding (100-d, random init) → LSTM (128) → Dense 6 (softmax), Adam (lr 0.001).

## Differences from the paper

| Item | Paper | Ours | Why |
|---|---|---|---|
| Dataset | 4,401 Indonesian tweets, 5 classes | 20,000 English tweets, 6 classes | Project requires a new dataset |
| Output layer | 5 units | 6 units | Number of classes |
| Embeddings | Saputri et al. Indonesian FastText, 100-d | Official English FastText (wiki-news), 300-d | English FastText is only published in 300-d |
| Stop words | NLTK Indonesian | NLTK English | Language of the data |
| Evaluation | 10-fold cross-validation | Fixed train / validation / test split | Project rules: tune on validation, test once |

All other layers and hyperparameters are the same as Table 7 and Section 3.8 of the paper.

## Project structure

```
config.py               all settings (paths, hyperparameters, seed)
requirements.txt        
src/preprocessing.py    cleaning data
src/data_Loading.py     download data
src/dataset_analysis    analaze data
src/text_processing.py  tokenization
src/embedding.py        FastText matrix
src/model.py            paper BiLSTM 
baseline.py             baseline LSTM
src/train.py            training (train + validation only)
src/evaluate.py         test-set evaluation (run once at the end)
src/demo.py             demo app
results/                curves, confusion matrices, metrics
```

## How to run (Google Colab with GPU)

```bash
git clone <repo-url>
cd emotion-bilstm
pip install -r requirements.txt

python -m src.data                      # download dataset + FastText (~650 MB)
python -m src.train --model bilstm      # paper model
python -m src.train --model baseline    # baseline
python -m src.evaluate --model bilstm   # test set, once
python -m src.evaluate --model baseline
python -m src.compare                   # results table
```

All commands must be run from the project root. The seed is set in `config.py` (default 42); use `--seed` to change it.

## Results

| Metric | Paper | Our BiLSTM | Baseline |
|---|---|---|---|
| Accuracy | 0.7083 |0.9255 |0.9145 |
| Macro F1 | 0.75 | 0.8842|0.8696 |

Fill in from `results/comparison_table.md`. Curves and confusion matrices are in `results/`.
