# Emotion Classification of English Tweets Using BiLSTM

**Deep Learning Course Project**

This project re-implements the Bidirectional LSTM (BiLSTM) approach presented by Glenn, LaCasse, and Cox (2023) for emotion classification, then evaluates it on a different public dataset of English tweets. A simpler one-layer LSTM is used as a baseline, and bonus experiments on the paper's own Indonesian dataset investigate whether the original BiLSTM can be improved.

---

## 1. Project Overview

The task is to identify the emotion expressed in an English tweet. The classifier predicts one of six emotion categories:

**Sadness · Joy · Love · Anger · Fear · Surprise**

The project reproduces the paper's BiLSTM architecture, evaluates it on a different dataset with the same task type, compares it with a simpler LSTM baseline, and adds bonus experiments and a demo app.

## 2. Research Paper

A. Glenn, P. LaCasse, and B. Cox (2023). **Emotion classification of Indonesian Tweets using Bidirectional LSTM.** *Neural Computing and Applications, 35*, 9567–9578.

[https://doi.org/10.1007/s00521-022-08186-1](https://doi.org/10.1007/s00521-022-08186-1)

The paper addresses five-class emotion classification of 4,401 Indonesian tweets. Its selected single-layer BiLSTM reports **70.83% mean validation accuracy** over 10-fold cross-validation.

The paper's result is a research reference, not a directly equivalent benchmark: our main experiments use English tweets, six classes, and a fixed held-out test set.

## 3. Dataset

**Dataset:** [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)  
**Language:** English · **Task:** Six-class emotion classification · **Total:** 20,000 samples

| Data split | Samples |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |
| **Total** | **20,000** |

The dataset differs from the Indonesian Twitter dataset used in the reference paper. Its six labels are sadness, joy, love, anger, fear, and surprise. The official split is kept unchanged. Classes are imbalanced (joy 33.5% of training data, surprise 3.6%).

## 4. Methodology

### Text Preprocessing
- Convert text to lowercase; remove URLs, @mentions, punctuation, numbers, and special characters.
- Remove English stop words (NLTK), as in the paper.
- Build the vocabulary from the training split only (15,064 entries including padding).
- Convert text into integer sequences and pad with zeros to 35 tokens (the longest cleaned training tweet).

### Word Embeddings

The project uses pre-trained English FastText vectors (`wiki-news-300d-1M-subword`) with a 300-dimensional, trainable embedding layer. Words not found in the FastText vocabulary are represented by zero vectors (93.1% of the vocabulary is covered).

### Training and Model Selection

The models use RMSprop and categorical cross-entropy. The best epoch is selected using validation accuracy. The test split is used once, at the end, and is not used to select any setting.

## 5. Model Architectures

### Paper BiLSTM

**Embedding → SpatialDropout1D → Bidirectional LSTM → Global Max Pooling → Dense → Dropout → Dense → Dropout → Softmax**

| Component | Configuration |
|---|---|
| Embedding | Trainable FastText, 300 dimensions |
| Spatial dropout | 0.2 |
| BiLSTM | 512 units per direction |
| LSTM dropout | 0.2 |
| Recurrent dropout | 0.2 |
| Pooling | Global Max Pooling |
| Dense layers | 512 and 256 units, ReLU |
| Dense dropout | 0.5 |
| Output | 6-class Softmax |

Total: 8,506,918 trainable parameters. Differences from the paper: English 300-d embeddings instead of Indonesian 100-d, 6 output classes instead of 5, and one fixed train / validation / test split instead of 10-fold cross-validation. All other settings follow the paper.

### LSTM Baseline

A one-layer LSTM with 64 units and a six-class Softmax output, trained on the same split, preprocessing, and embeddings.

### Training Configuration

| Setting | Value |
|---|---|
| Optimizer | RMSprop |
| Learning rate | 0.001 |
| RMSprop rho | 0.9 |
| Loss | Categorical cross-entropy |
| Batch size | 64 |
| Epochs | 20 |
| Random seed | 42 (bonus: 42, 43, 44) |

## 6. Main Experimental Results

The main experiment compares the paper BiLSTM with the one-layer LSTM baseline on the held-out English test set (single run, seed 42).

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Training time |
|---|---:|---:|---:|---:|---:|
| LSTM Baseline | 92.00% | 87.31% | 90.10% | 88.60% | 0.9 min |
| **Paper BiLSTM** | **92.75%** | **88.98%** | **88.06%** | **88.41%** | 14.2 min |

The BiLSTM has slightly higher test accuracy (15 more correct tweets out of 2,000, within the sampling noise of the test set); the baseline has slightly higher macro-F1. The weakest classes for both models are love and surprise, the two smallest training classes.

### Comparison with the Reference Paper

| Study | Dataset | Evaluation protocol | Accuracy |
|---|---|---|---:|
| Glenn et al. (2023) | Indonesian tweets, 5 classes | Mean validation accuracy over 10 folds | 70.83% |
| Our BiLSTM | English `dair-ai/emotion`, 6 classes | Held-out test set | 92.75% |
| Our BiLSTM on the paper's dataset (bonus) | Indonesian tweets, 5 classes | Test set, mean of 3 seeds | 66.74% |

These values are not a direct benchmark. The datasets differ in language, size, number of classes, label characteristics, and evaluation protocol. On the paper's own dataset our replication reaches 69.62% mean validation accuracy, about 1.2 points below the paper.

## 7. Bonus Experiments

Run on the paper's own Indonesian dataset ([Kaggle](https://www.kaggle.com/datasets/dennisherdi/indonesian-twitter-emotion), 4,401 tweets) with the paper's FastText vectors, using one stratified 80/10/10 split (3,520 / 440 / 441) so that every model is compared on the same data.

| Variant | Modification | Motivation |
|---|---|---|
| **Improved BiLSTM** | FastText sub-word vectors for unknown words, stop words kept, post-padding with mask, attention / max-average pooling, smaller head, learning-rate schedule, early stopping | Reduce overfitting and the loss of negation and slang words |
| **Hybrid IndoBERTweet + BiLSTM** | Pre-trained IndoBERTweet encoder feeds a BiLSTM (128 units per direction), masked max + mean pooling | Contextual, sub-word representations pre-trained on Indonesian tweets |

### Variant Selection

All candidates are compared on the validation split only (improved BiLSTM: 4 variants; hybrid: 64 vs 128 BiLSTM units). The test set is used once per run.

### Three-Seed Comparison (seeds 42, 43, 44)

| Model | Validation accuracy | Test accuracy (mean ± std) | Macro-F1 (mean) |
|---|---:|---:|---:|
| Baseline LSTM | 67.05% | 63.04% ± 1.30 | 63.83% |
| Paper BiLSTM (our replication) | 69.62% | 66.74% ± 0.91 | 67.85% |
| Improved BiLSTM | 65.61% | 62.81% ± 3.43 | 63.81% |
| **Hybrid IndoBERTweet + BiLSTM** | **78.64%** | **78.08% ± 1.57** | **78.45%** |

The BiLSTM-only changes did not help (reported as a negative result). The hybrid improves test accuracy by 11.3 points over our replication on the same data, split, and seeds.

## 8. Evaluation and Visual Analysis

The evaluation includes test accuracy, per-class precision / recall / F1, macro precision / recall / F1, row-normalised confusion matrices, and training and validation accuracy and loss curves for every model. The BiLSTM overfits after about epoch 4 (validation loss rises while training loss keeps falling), so the best epoch is chosen on validation accuracy.

## 9. Discussion

Our 92.75% is far above the paper's 70.83% mainly because `dair-ai/emotion` is easier and four times larger: its labels come from emotion hashtags and most tweets follow the pattern "i feel + emotion word", while the paper's tweets contain slang and sarcasm. The embedding also covers more of our vocabulary (93.1% vs 79.9% on the paper's data). On the paper's own dataset the same architecture comes close to the paper's number, so the gap comes from the data and the evaluation protocol rather than the model.

Comparisons with the paper must account for the differences between the datasets and between cross-validation validation accuracy and held-out test accuracy. GPU training is not bit-identical, so differences below about one point should not be over-interpreted.

## 10. Repository and How to Run

| File | Content |
|---|---|
| `DL_Project_BiLSTM_Emotion.ipynb` | Main project: dair-ai/emotion, paper BiLSTM, baseline, comparison, Gradio demo |
| `indonesian_hybrid_bert_bilstm.ipynb` | Bonus: paper's Indonesian dataset, improved BiLSTM, hybrid IndoBERTweet + BiLSTM, Gradio demo |
| `requirements.txt` | Python packages |
| `report/` | Project report and presentation |

**Data (not stored in the repo)**
- dair-ai/emotion: downloaded by the notebook with `datasets.load_dataset("dair-ai/emotion")`.
- English FastText vectors: `wiki-news-300d-1M-subword`, downloaded by the notebook ([source](https://fasttext.cc/docs/en/english-vectors.html)).
- Bonus only: Indonesian Twitter Emotion dataset and the paper's FastText model ([Kaggle](https://www.kaggle.com/datasets/amirahassanali/pretrained)), downloaded with a Kaggle token; IndoBERTweet (`indolem/indobertweet-base-uncased`) from Hugging Face.

**Run**
1. Open the notebook in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Run all cells from top to bottom. The paper BiLSTM takes about 14 minutes (recurrent dropout 0.2 disables the fast cuDNN kernel); the baseline about 1 minute. The bonus notebook needs a Colab secret named `KAGGLE_API_TOKEN`; each hybrid run takes 5 to 7 minutes.
3. The last cells launch a Gradio demo; type a sentence to see the predicted emotion and class probabilities.

Locally: `pip install -r requirements.txt`, then `jupyter notebook` (a GPU is strongly recommended). Seeds are fixed for Python, NumPy, and TensorFlow / PyTorch.

## 11. References

1. Glenn, A., LaCasse, P., & Cox, B. (2023). *Emotion classification of Indonesian Tweets using Bidirectional LSTM*. Neural Computing and Applications, 35, 9567–9578. [https://doi.org/10.1007/s00521-022-08186-1](https://doi.org/10.1007/s00521-022-08186-1)
2. Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). *CARER: Contextualized Affect Representations for Emotion Recognition*. Proceedings of EMNLP 2018.
3. Hugging Face dataset: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)
4. FastText English word vectors: [wiki-news-300d-1M](https://fasttext.cc/docs/en/english-vectors.html)
5. Koto, F., Lau, J. H., & Baldwin, T. (2021). *IndoBERTweet*. EMNLP 2021.

---

**Deep Learning Course Project — Emotion Classification of English Tweets Using BiLSTM**
