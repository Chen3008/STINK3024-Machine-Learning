# STINK3024 Machine Learning — Final Project

Sentiment Classification of Amazon Trustpilot Reviews: A Comparative Study of Text Representations, Machine Learning Classifiers and Class Weighting.

## Dataset

Source: [Amazon Reviews Dataset (dongrelaxman, Kaggle)](https://www.kaggle.com/datasets/dongrelaxman/amazon-reviews-dataset).

The repository includes two datasets:

- `Amazon_Reviews_cleaned.csv`: Cleaned dataset from Assignment 1.
- `Amazon_Reviews_Assignment2.csv`: Final binary sentiment dataset
  containing 19,558 reviews with predefined train/test splits
  and five-fold cross-validation assignments.

All classification experiments use `Amazon_Reviews_Assignment2.csv`.

The `prepare_assignment2.py` script is provided to reproduce the
dataset preparation process from `Amazon_Reviews_cleaned.csv`.
There is no need to rerun dataset preparation before training.

## Source code and execution

Use a Python environment with the packages in `requirements.txt` (install with `pip install -r requirements.txt`). These are dependency names, not a verified version lockfile. BERT notebooks use Google Colab's file-upload interface; install any missing dependencies in Colab, upload the prepared CSV when prompted, and use a GPU if available.

| Representation | Baseline (Assignment 2) | Class weighting (Final Project)    |
| -------------- | ----------------------- | ---------------------------------- |
| TF-IDF         | `A2_01_TFIDF.ipynb`     | `A3_01_TFIDF_ClassWeighting.ipynb` |
| Word2Vec       | `A2_02_Word2Vec.py`     | `A3_02_Word2Vec_ClassWeighting.py` |
| BERT           | `A2_03_BERT.ipynb`      | `A3_03_BERT_ClassWeighting.ipynb`  |

- TF-IDF: run the baseline notebook before the weighted notebook, or use the two supplied baseline CSVs in the working directory. Run cells in order.
- Word2Vec: run `python A2_02_Word2Vec.py` and `python A3_02_Word2Vec_ClassWeighting.py` separately from this folder. Each script writes its own results directory.
- BERT: run the notebooks in Colab. The final-project notebook also contains baseline and diagnostic analyses. Original Assignment 2 source is retained separately.

## Experimental settings

All pipelines use the predefined 80/20 split, five CV folds, seed 42 and mean validation Macro F1 for model selection. XGBoost uses 100 estimators, histogram splitting, maximum depth in {3, 6, 9} and learning rate in {0.05, 0.1}. Baseline XGBoost uses `scale_pos_weight=1`. In the additional weighted experiments, TF-IDF and BERT compute the negative/positive ratio from the training portion, whereas Word2Vec fixes it at 2.61. No undersampling is used in the reported final experiments.

## Saved results

`Results/` contains the supplied baseline and weighted summary files and CV records for the three representations, plus Word2Vec test predictions and plots. `Figures/` contains the corrected report comparison figures. Saved model binaries and superseded undersampling experiments are omitted. Some BERT per-review diagnostic outputs and separate TF-IDF feature-importance source/output were not included in the supplied archives. The supplied code and outputs are preserved; a complete independent rerun has not been performed. Timings and exact results may vary with library versions and hardware.
