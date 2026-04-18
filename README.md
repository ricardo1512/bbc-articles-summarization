# Information Retrieval 2026 — Unsupervised and Supervised Summarization Project

This project is organized into two complementary parts that explore different approaches to **automatic text summarization** and **supervised information retrieval / learning to rank** using the **BBC News Summary dataset**.

The first notebook focuses on **unsupervised summarization**, comparing extractive and abstractive baselines such as BM25, embedding-based MMR, and pretrained generative models, and evaluating them with ROUGE, BERTScore, MAP, and statistical tests. The second notebook focuses on **supervised methods**, including fine-tuning a seq2seq model and building a supervised sentence-ranking pipeline using XGBoost and MLP, then comparing these methods against the unsupervised baselines.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Part I — Unsupervised Summarization](#part-i--unsupervised-summarization)
- [Part II — Supervised Summarization](#part-ii--supervised-summarization-and-ir)
- [Metrics and Evaluation](#metrics-and-evaluation)
- [Experiments](#experiments)
- [Main Findings](#main-findings)
- [Dependencies](#dependencies)
- [How to Run](#how-to-run)
- [Generated Files and Caches](#generated-files-and-caches)
- [Authors](#authors)
- [Final Notes](#final-notes)

---

## Overview

This project studies the generation of news summaries from BBC articles by comparing methods with different levels of complexity, interpretability, and computational cost.

The work is split into two notebooks:
- **Part I** focuses on **unsupervised summarization** experiments, mainly extractive and abstractive methods without task-specific training on labeled summary data.
- **Part II** focuses on **supervised summarization and ranking**, including fine-tuning and sentence-level learning-to-rank models.

The project was designed to keep the same corpus, evaluation strategy, and statistical analysis pipeline across both parts.

---

## Project Structure

The repository is centered around two main notebooks:

- `G09_P1_notebook.ipynb`: Part I — Unsupervised Summarization.
- `G09_P2_notebook.ipynb`: Part II — Supervised Summarization.

Each notebook includes:
- data loading and organization;
- reusable utility functions;
- model implementation;
- summary generation;
- quantitative evaluation;
- visualizations;
- statistical testing;
- caching of intermediate results.

### Logical workflow

1. Load articles and reference summaries.
2. Preprocess text and build utility functions.
3. Implement the summarization/ranking models.
4. Generate summaries.
5. Evaluate with ROUGE, BERTScore, and IR metrics.
6. Compare models statistically and visually.

---

## Dataset

The project uses the **BBC News Summary dataset**, which contains news articles and reference summaries organized by category in subfolders.

The categories used are:
- `business`
- `entertainment`
- `politics`
- `sport`
- `tech`

In total, the dataset includes **2225 articles** and **2225 summaries** distributed across the 5 categories.

### Expected folder layout

- `Articles/`
  - `business/`
  - `entertainment/`
  - `politics/`
  - `sport/`
  - `tech/`
- `Summaries/`
  - same category structure

Each `.txt` file corresponds to one document, and the numeric document ID is extracted from the filename.

---

## Part I — Unsupervised Summarization

Part I investigates automatic summarization from three complementary unsupervised perspectives:
1. **extractive summarization with BM25**;
2. **extractive summarization with embeddings and MMR**;
3. **abstractive summarization with pretrained generative models**.

The notebook compares the methods using lexical and semantic evaluation metrics, together with statistical tests to validate observed differences.

### 1. Data loading and utilities

The first section implements functions to:
- load articles and summaries by category;
- sample random documents;
- normalize text;
- split documents into sentences;
- extract relevant terms;
- compute statistics and visualizations.

These utilities provide the shared foundation for all summarization experiments.

### 2. Extractive summarization

The extractive part is implemented in several variants.

#### 2.1 BM25-based extractive summarization
BM25 scores sentences according to how relevant their terms are to the document and to the global corpus statistics.

Main components:
- construction of a global sentence-level index;
- BM25 scoring of sentences;
- optional use of **MMR (Maximal Marginal Relevance)** to reduce redundancy;
- summary selection under length constraints.

#### 2.2 Embedding-based extractive summarization
The notebook also uses sentence embeddings from models such as:
- `MiniLM`
- `MPNet`

Sentences are ranked by cosine similarity, and MMR can also be applied to encourage diversity.

### 3. Generative summarization

Part I also includes abstractive summarization with pretrained seq2seq models, including smaller variants and models such as `DistilBART`.

The workflow:
- load tokenizer and model;
- define generation limits;
- generate summaries for sampled documents;
- evaluate outputs with ROUGE and BERTScore.

### 4. Evaluation and comparison

The models are compared using:
- **ROUGE-1**
- **ROUGE-2**
- **ROUGE-L**
- **BERTScore**
- **Average Precision (AP)**
- **Mean Average Precision (MAP)**
- fixed-length **F-score**

The notebook also produces:
- boxplots by model;
- boxplots by category;
- precision-recall curves;
- MAP curves for different MMR settings.

### 5. Statistical testing

To validate differences between models, the notebook uses:
- paired t-test;
- Mann-Whitney U test;
- Cohen’s d;
- Bonferroni correction.

This makes it possible to distinguish real improvements from random variation.

---

## Part II — Supervised Summarization and IR

Part II develops a supervised approach to summarization and sentence ranking, combining fine-tuning of a generative model with a sentence-level learning-to-rank pipeline.

### 1. Fine-tuning a seq2seq model

The notebook fine-tunes `facebook/bart-base` on the BBC dataset.

The process includes:
- creating stratified train/test splits by category;
- tokenizing articles and summaries;
- setting training hyperparameters;
- training with `Seq2SeqTrainer`;
- saving checkpoints and cached outputs.

The tested configurations include:
- **3 epochs, learning rate 5e-5**
- **6 epochs, learning rate 5e-5**
- **3 epochs, learning rate 1e-5**

### 2. Generative model evaluation

The generative models are evaluated with the same metrics used in Part I:
- ROUGE-1
- ROUGE-2
- ROUGE-L
- BERTScore

The results show that the best-performing fine-tuned configuration is the one trained for **6 epochs with learning rate 5e-5**.

### 3. Supervised learning to rank

The second half of Part II builds a supervised sentence-ranking system.

The feature set includes:
- positional features;
- lexical features;
- similarity and relevance features;
- structural features;
- topicality features based on LDA;
- BM25 and embedding-based features;
- sentence labels aligned with the reference summaries.

### 4. Supervised models

Two main classifiers are trained:
- **XGBoost**
- **MLP**

Both models estimate the probability that a sentence belongs in the summary, which is then used to generate extractive summaries.

### 5. Cross-category evaluation

The notebook also includes a **leave-one-category-out** evaluation to measure how well the models generalize to unseen categories.

### 6. Final comparison

The final section compares:
- BM25;
- MiniLM;
- XGBoost;
- MLP.

The comparison includes tables, plots, and statistical tests to identify the most robust method in this setting.

---

## Metrics and Evaluation

The project uses a combination of metrics that capture different aspects of summary quality.

### Automatic metrics

- **ROUGE-1**: unigram overlap.
- **ROUGE-2**: bigram overlap.
- **ROUGE-L**: longest common subsequence.
- **BERTScore**: semantic similarity.
- **Average Precision (AP)**: ranking quality per document.
- **Mean Average Precision (MAP)**: average AP across the dataset.
- **F-score**: fixed-length summary evaluation.

### Statistical analysis

The following tests are used throughout the project:
- paired t-test;
- Mann-Whitney U test;
- Cohen’s d;
- Bonferroni correction.

This provides a more rigorous comparison than averages alone.

---

## Experiments

The notebooks include a large number of experiments:
- category distribution analysis of the BBC dataset;
- BM25 evaluation with several MMR values;
- MAP evaluation by category;
- comparison between BM25 and embedding-based methods;
- abstractive generation with pretrained models;
- fine-tuning BART with multiple hyperparameter settings;
- train/test split creation;
- feature extraction for learning to rank;
- training and evaluation of XGBoost and MLP;
- comparison of supervised and unsupervised approaches.

---

## Main Findings

The notebooks already contain several important results.

### Part I

- The BM25 experiments indicate that the best MAP values were obtained around **lambda = 0.0** and **lambda = 0.25**, with no statistically significant difference between them in the reported paired test.
- MMR influences the diversity and quality of extracted summaries.
- Embedding-based methods and generative models were directly compared against extractive baselines.

### Part II

- The original BART model performs below the fine-tuned variants.
- The configuration **FTep6lr5e-5** is the strongest among the tested fine-tuned models.
- The supervised XGBoost and MLP models are evaluated against each other and against the baselines.
- The final comparison includes supervised and unsupervised summarization methods.

### Example result table

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore |
|---|---:|---:|---:|---:|
| Original BART | 0.5886 | 0.4138 | 0.3544 | 0.8914 |
| FT ep3 lr5e-5 | 0.6856 | 0.5832 | 0.4779 | 0.9227 |
| FT ep6 lr5e-5 | 0.7089 | 0.6114 | 0.5001 | 0.9267 |
| FT ep3 lr1e-5 | 0.6117 | 0.5026 | 0.4241 | 0.9106 |

---

## Dependencies

The notebooks use libraries from NLP, machine learning, deep learning, and visualization.

### Main Python packages

- `numpy`
- `pandas`
- `matplotlib`
- `spacy`
- `rougescore`
- `bertscore`
- `torch`
- `transformers`
- `datasets`
- `sentence-transformers`
- `scikit-learn`
- `scipy`
- `xgboost`
- `tensorflow`
- `gensim`

### Additional requirements

- GPU/CUDA is recommended for faster generation and fine-tuning.
- The spaCy model `en_core_web_sm` must be installed.
- The notebooks create and reuse `.pkl` and `.json` cache files to avoid recomputation.

---

## How to Run

1. Clone the repository.
2. Make sure the `Articles/` and `Summaries/` folders follow the expected structure.
3. Install the required Python dependencies.
4. Open the desired notebook in Jupyter or Colab.
5. Run the cells in order, respecting the cache flags when needed.

### Recommended execution order

- Run **Part I** first to generate the baseline experiments and caches.
- Then run **Part II**, which reuses compatible data structures and baseline results.
- Disable cache reuse only if you want to recompute expensive experiments.

---

## Generated Files and Caches

The notebooks save several intermediate files for persistence and faster re-execution.

### Part I
- `Data/indexextrunsup.pkl`
- `Results/bm25lambdaresults.pkl`
- `Results/bm25rankresults.pkl`
- `Results/bm25betaresults.pkl`
- `Data/bm25generatedsummaries.pkl`
- `Results/bm25summarizationevalresults.pkl`
- image files in `Images/`

### Part II
- `Data/barttestsummaries.json`
- `Data/bartfinetunedtestsummaries*.json`
- `Results/finetuningevalresults.pkl`
- `Data/trainset.pkl`
- `Data/testset.pkl`
- `Data/trainDataExtracted.pkl`
- `Data/testDataExtracted.pkl`
- `Results/xgbsummarizationevalresults.pkl`
- `Results/mlpsummarizationevalresults.pkl`
- additional caches reused in the final comparison

---

## Authors

**Ricardo de Jesus Vicente Tavares** 

---

## Final Notes

This project provides a broad and rigorous comparison of summarization methods, covering unsupervised, abstractive, and supervised approaches.

Its main strength lies in combining:
- feature engineering,
- classical IR methods,
- neural models,
- fine-tuning,
- and statistical evaluation.

The result is a modular, reusable, and academically solid project that works well as a final report, technical study, or starting point for future extensions.