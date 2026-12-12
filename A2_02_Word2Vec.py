"""Word2Vec Assignment 2: one script for tuning, final training, saving and plots.
Full: python word2vec_complete.py
Reuse previous settings: python word2vec_complete.py --reuse-best word2vec_results/final_lr_svm_xgb.csv
Dependencies: pip install pandas numpy gensim scikit-learn xgboost matplotlib joblib openpyxl
Regenerate graphs (no training): python word2vec_complete.py --plots-only
"""
import argparse
import ast
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from gensim.models import Word2Vec, KeyedVectors
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from threadpoolctl import threadpool_limits

SEED = 42
EPOCHS = 10
ROOT = Path(__file__).resolve().parent
GRIDS = {
    "lr": {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
    "svm": {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
    "xgb": {"max_depth": [3, 6, 9], "learning_rate": [0.05, 0.1]},
}
NAMES = {"lr": "Logistic Regression", "svm": "Linear SVM", "xgb": "XGBoost"}


def log(message):
    print(message, flush=True)  # Show immediately rather than buffering output.


# 1. Convert reviews to lowercase words, preserving English contractions.
def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


# 2. Gensim calls this function after each completed Word2Vec epoch.
class EpochProgress(CallbackAny2Vec):
    def __init__(self, total):
        self.total = total
        self.epoch = 0

    def on_epoch_begin(self, model):
        self.start = perf_counter()

    def on_epoch_end(self, model):
        self.epoch += 1
        log(f"  Word2Vec epoch {self.epoch}/{self.total} completed "
            f"({perf_counter() - self.start:.2f}s)")


# 3. Mean pooling. Unknown words are ignored; empty vectors become zeros.
def review_vector(tokens, w2v):
    kv = w2v.wv if isinstance(w2v, Word2Vec) else w2v
    vectors = [kv[word] for word in tokens if word in kv]
    if not vectors:
        return np.zeros(w2v.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def transform(texts, w2v):
    return np.array([review_vector(tokenize(text), w2v) for text in texts])


# 4. Fit Word2Vec ONLY on the current training data.
def fit_features(texts):
    start = perf_counter()
    tokens = [tokenize(text) for text in texts]
    log(f"  Training Word2Vec on {len(tokens):,} reviews...")
    w2v = Word2Vec(sentences=tokens, vector_size=100, window=5,
                   min_count=2, sg=1, epochs=EPOCHS, seed=SEED, workers=1,
                   callbacks=[EpochProgress(EPOCHS)])
    features = np.array([review_vector(t, w2v) for t in tokens])
    elapsed = perf_counter() - start
    log(f"  Feature preparation: {elapsed:.2f}s | vocabulary: {len(w2v.wv):,}")
    return w2v, features, elapsed


# 5. Create a NEW classifier for each setting and each fold.
def make_model(name, params):
    if name == "lr":
        return LogisticRegression(solver="lbfgs", max_iter=1000,
                                  random_state=SEED, **params)
    if name == "svm":
        return LinearSVC(max_iter=5000, random_state=SEED, **params)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=100, objective="binary:logistic",
                         eval_metric="logloss", tree_method="hist",
                         scale_pos_weight=1, random_state=SEED, n_jobs=1,
                         **params)



# 6. One helper for all classifier fitting and scoring.
def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)


def fit_classifier(name, params, X, y):
    model = make_model(name, params)
    start = perf_counter()
    model.fit(X, y)
    return model, perf_counter() - start


def save_workbook(path, sheets):
    """Group related tables into a single Excel file with readable headers."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, data in sheets.items():
            data.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="23466A")
            for i, column in enumerate(data.columns, 1):
                width = max([len(str(column))] + [len(str(v)) for v in data[column].head(100)])
                ws.column_dimensions[get_column_letter(i)].width = min(65, max(13, width + 3))
                if any(k in str(column) for k in ("f1", "accuracy", "precision", "recall", "auc", "seconds")) or column in ("train_mean", "train_std", "val_mean", "val_std"):
                    for cell in list(ws.columns)[i - 1][1:]:
                        if isinstance(cell.value, (int, float)):
                            cell.number_format = "0.0000"


def cv_summary(cv):
    return cv.groupby(["classifier", "setting", "params"], as_index=False).agg(
        cv_mean_macro_f1=("validation_macro_f1", "mean"),
        cv_std_macro_f1=("validation_macro_f1", lambda x: x.std(ddof=0)))


def tune(train, names, out):
    settings = {name: list(ParameterGrid(GRIDS[name])) for name in names}
    rows = []
    total = 5 * sum(len(v) for v in settings.values())
    start = perf_counter()
    for fold in range(5):
        fit = train[train.cv_fold != fold]
        val = train[train.cv_fold == fold]
        log(f"\n=== CV fold {fold+1}/5 ===")
        w2v, X_fit, _ = fit_features(fit.review_text)
        X_val = transform(val.review_text, w2v)
        for name in names:
            for i, params in enumerate(settings[name], 1):
                log(f"[{len(rows)+1}/{total}] {name} | {params}")
                model, seconds = fit_classifier(name, params, X_fit, fit.label)
                train_f1 = macro_f1(fit.label, model.predict(X_fit))
                val_f1 = macro_f1(val.label, model.predict(X_val))
                rows.append(dict(classifier=name, setting=i, params=str(params), cv_fold=fold,
                    training_samples=len(fit), training_macro_f1=train_f1,
                    validation_macro_f1=val_f1, classifier_fit_seconds=seconds))
                log(f"  Train F1={train_f1:.4f} | Val F1={val_f1:.4f} | {seconds:.3f}s")
        # Save progress after every fold in the same workbook.
        save_workbook(out / "hyperparameter_results.xlsx", {"CV details": pd.DataFrame(rows)})
    elapsed = perf_counter() - start
    cv = pd.DataFrame(rows)
    best = {}
    summary = cv_summary(cv)
    save_workbook(out / "hyperparameter_results.xlsx", {"CV summary": summary, "CV details": cv})
    for name in names:
        group = summary[summary.classifier == name]
        winner = group.loc[group.cv_mean_macro_f1.idxmax()]
        best[name] = dict(params=ast.literal_eval(winner.params),
                          mean=float(winner.cv_mean_macro_f1), std=float(winner.cv_std_macro_f1))
        log(f"BEST {name}: {best[name]}")
    return best, cv, elapsed


def load_best(path, names):
    previous = (pd.read_excel(path, sheet_name="Test metrics")
                if path.suffix.lower() == ".xlsx" else pd.read_csv(path))
    best = {}
    for name in names:
        row = previous.loc[previous.classifier == NAMES[name]].iloc[0]
        best[name] = dict(params=ast.literal_eval(row.best_params),
                          mean=float(row.cv_mean_macro_f1), std=float(row.cv_std_macro_f1))
    return best


def metrics(y, pred, score):
    return dict(test_accuracy=accuracy_score(y, pred),
        test_macro_precision=precision_score(y, pred, labels=[0,1], average="macro", zero_division=0),
        test_macro_recall=recall_score(y, pred, labels=[0,1], average="macro", zero_division=0),
        test_macro_f1=macro_f1(y, pred),
        test_roc_auc=roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan)


# 7. Final training happens only once. Save the exact models and predictions.
def final_train(train, test, best, out):
    log("\n=== Final training on all training reviews ===")
    w2v, X_train, feature_time = fit_features(train.review_text)
    models = {}
    for name, info in best.items():
        models[name] = fit_classifier(name, info["params"], X_train, train.label)
    start = perf_counter()
    X_test = transform(test.review_text, w2v)
    transform_time = perf_counter() - start
    y = test.label.to_numpy()
    predictions = test[["review_id", "year", "label"]].reset_index(drop=True).copy()
    results = []
    for name, (model, fit_time) in models.items():
        start = perf_counter()
        pred = model.predict(X_test)
        prediction_time = perf_counter() - start
        score = (model.decision_function(X_test) if name == "svm"
                 else model.predict_proba(X_test)[:, 1])
        info = best[name]
        row = dict(classifier=NAMES[name], best_params=str(info["params"]),
            cv_mean_macro_f1=info["mean"], cv_std_macro_f1=info["std"],
            **metrics(y, pred, score), feature_preparation_seconds=feature_time,
            classifier_training_seconds=fit_time, total_training_seconds=feature_time+fit_time,
            test_inference_seconds=transform_time+prediction_time)
        results.append(row)
        predictions[f"{name}_prediction"] = pred
        predictions[f"{name}_score"] = score
        log(f"{NAMES[name]} | Test Macro F1={row['test_macro_f1']:.4f}")
    predictions.to_csv(out / "test_predictions.csv", index=False)
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    # KeyedVectors contain the learned word vectors needed to predict future reviews.
    w2v.wv.save(str(model_dir / "word2vec.kv"), separately=[])
    for name, (model, _) in models.items():
        joblib.dump(model, model_dir / f"{name}.joblib")
    log("Saved final predictions, word vectors and classifiers.")
    return pd.DataFrame(results), predictions


# 8. Learning curves need fresh models for smaller training sets.
# Full-size scores are reused from tuning whenever available.
def learning_curves(train, best, cv=None):
    rows = []
    for fold in range(5):
        fit = train[train.cv_fold != fold]
        val = train[train.cv_fold == fold]
        half, _ = train_test_split(fit, train_size=0.5, stratify=fit.label, random_state=SEED)
        quarter, _ = train_test_split(half, train_size=0.5, stratify=half.label, random_state=SEED)
        for fraction, subset in [(0.25, quarter), (0.5, half), (1.0, fit)]:
            log(f"\nLearning curve | fold {fold+1}/5 | {fraction:.0%} | n={len(subset)}")
            if fraction == 1.0 and cv is not None and "training_macro_f1" in cv.columns:
                for name, info in best.items():
                    match = cv[(cv.classifier == name) & (cv.cv_fold == fold) &
                               (cv.params.map(ast.literal_eval).map(lambda x: x == info['params']))].iloc[0]
                    rows.append(dict(classifier=NAMES[name], cv_fold=fold, training_fraction=fraction,
                        training_samples=len(subset), training_macro_f1=match.training_macro_f1,
                        validation_macro_f1=match.validation_macro_f1))
                log("  Reused full-size CV scores; no repeat training.")
            else:
                w2v, X_fit, _ = fit_features(subset.review_text)
                X_val = transform(val.review_text, w2v)
                for name, info in best.items():
                    model, _ = fit_classifier(name, info['params'], X_fit, subset.label)
                    tr = macro_f1(subset.label, model.predict(X_fit))
                    va = macro_f1(val.label, model.predict(X_val))
                    rows.append(dict(classifier=NAMES[name], cv_fold=fold, training_fraction=fraction,
                        training_samples=len(subset), training_macro_f1=tr, validation_macro_f1=va))
                    log(f"  {name}: Train F1={tr:.4f} | Val F1={va:.4f}")
    return pd.DataFrame(rows)


# 9. Report outputs use saved predictions only, not model fitting.
def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {path.name}")


def report_tables(predictions):
    y = predictions.label.to_numpy()
    recent = predictions.year.between(2019, 2024).to_numpy()
    reports, recent_rows = [], []
    for name, display in NAMES.items():
        if f"{name}_prediction" not in predictions:
            continue
        pred = predictions[f"{name}_prediction"].to_numpy()
        score = predictions[f"{name}_score"].to_numpy()
        if recent.any():
            recent_rows.append(dict(classifier=display, n_test=int(recent.sum()),
                **metrics(y[recent], pred[recent], score[recent])))
        report = classification_report(y, pred, labels=[0,1], target_names=["Negative", "Positive"],
                                       output_dict=True, zero_division=0)
        for label in ["Negative", "Positive", "macro avg", "weighted avg"]:
            reports.append(dict(classifier=display, label=label, **report[label]))
    return pd.DataFrame(reports), pd.DataFrame(recent_rows)


def learning_summary(details):
    return details.groupby(["classifier", "training_fraction"], as_index=False).agg(
        training_samples=("training_samples", "mean"), train_mean=("training_macro_f1", "mean"),
        train_std=("training_macro_f1", "std"), val_mean=("validation_macro_f1", "mean"),
        val_std=("validation_macro_f1", "std"))


def plot_results(out):
    # Read saved data only. No Word2Vec or classifier training here.
    predictions = pd.read_csv(out / "test_predictions.csv")
    y = predictions.label.to_numpy()
    names = [name for name in NAMES if f"{name}_prediction" in predictions]
    cm_fig, cm_axes = plt.subplots(1, len(names), figsize=(4.8*len(names), 4.7), squeeze=False)
    roc_fig, roc_ax = plt.subplots(figsize=(7, 5.5))
    for name, ax in zip(names, cm_axes[0]):
        pred = predictions[f"{name}_prediction"].to_numpy()
        score = predictions[f"{name}_score"].to_numpy()
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0,1],
            display_labels=["Negative", "Positive"], cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(NAMES[name])
        RocCurveDisplay.from_predictions(y, score, name=NAMES[name], ax=roc_ax)
    cm_fig.suptitle(f"Word2Vec — Confusion matrices (test n={len(y):,})", fontsize=14)
    save_fig(cm_fig, out / "confusion_matrices.png")
    roc_ax.plot([0,1], [0,1], "--", color="gray", label="Random classifier")
    roc_ax.set_title("Word2Vec — ROC curves on held-out test set")
    roc_ax.legend(loc="lower right")
    save_fig(roc_fig, out / "roc_curves.png")
    with pd.ExcelFile(out / "final_results.xlsx") as book:
        if "Learning summary" not in book.sheet_names:
            return
        summary = pd.read_excel(book, sheet_name="Learning summary")
    fig, axes = plt.subplots(1, len(names), figsize=(5.2*len(names), 4.8), squeeze=False, sharey=True)
    # Shared y-axis for fair visual comparison; include the full observed spread.
    lower = min((summary.train_mean-summary.train_std).min(),
                (summary.val_mean-summary.val_std).min())
    ymin = max(0, np.floor((lower-0.02)*10)/10)
    for name, ax in zip(names, axes[0]):
        group = summary[summary.classifier == NAMES[name]].sort_values("training_fraction")
        x = group.training_samples.to_numpy()
        for prefix, label in [("train", "Training Macro F1"), ("val", "CV validation Macro F1")]:
            mean = group[f"{prefix}_mean"].to_numpy()
            std = group[f"{prefix}_std"].to_numpy()
            line, = ax.plot(x, mean, "o-", label=label)
            ax.fill_between(x, np.maximum(0,mean-std), np.minimum(1,mean+std),
                            color=line.get_color(), alpha=0.15)
        ax.set(xlabel="Training reviews per fold (mean)", ylabel="Macro F1-score",
               title=NAMES[name], ylim=(ymin,1.01))
        ax.set_xticks(x, [f"{round(v):,}" for v in x])
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Word2Vec — Learning curves (mean ± 1 SD across 5 folds)", fontsize=14)
    save_fig(fig, out / "learning_curves.png")


def run(df, names, out, reuse_best=None, skip_learning=False):
    out.mkdir(parents=True, exist_ok=True)
    train = df[df.split == "train"]
    test = df[df.split == "test"]
    assert set(train.cv_fold.unique()) == set(range(5))
    assert set(test.cv_fold.unique()) == {-1}
    if reuse_best:
        best = load_best(reuse_best, names)
        cv, tuning_time = None, None
        log("Reusing previous best hyperparameters; skipping tuning.")
        # Bring old tuning evidence forward if it is in the same folder.
        candidates = [reuse_best.parent / "hyperparameter_results.xlsx", reuse_best.parent / "cv_results.csv",
                      reuse_best.parent / ("cv_" + reuse_best.stem.removeprefix("final_") + ".csv")]
        for candidate in candidates:
            if candidate.is_file():
                cv = (pd.read_excel(candidate, sheet_name="CV details") if candidate.suffix == ".xlsx"
                      else pd.read_csv(candidate))
                cv = cv[cv.classifier.isin(names)]
                # Reuse full-size learning scores only if all matching entries exist.
                if not all(len(cv[(cv.classifier == name) & (cv.cv_fold == fold) &
                    cv.params.map(ast.literal_eval).map(lambda p: p == info["params"])]) == 1
                    for name, info in best.items() for fold in range(5)):
                    cv = None
                    continue
                save_workbook(out / "hyperparameter_results.xlsx", {"CV summary": cv_summary(cv), "CV details": cv})
                break
        if cv is None:
            save_workbook(out / "hyperparameter_results.xlsx", {"Selected settings": pd.DataFrame([
                dict(classifier=NAMES[name], best_params=str(info["params"]), cv_mean_macro_f1=info["mean"],
                     cv_std_macro_f1=info["std"]) for name, info in best.items()]),
                "Notes": pd.DataFrame({"note": ["Previous best settings imported; full CV details unavailable. Keep your original tuning records."]})})
    else:
        best, cv, tuning_time = tune(train, names, out)
    results, predictions = final_train(train, test, best, out)
    reports, recent = report_tables(predictions)
    info = dict(reused_best_from=str(reuse_best) if reuse_best else "No",
        shared_tuning_seconds=tuning_time, seed=SEED, threads=1,
        training_reviews=len(train), test_reviews=len(test), classifiers=", ".join(names),
        word2vec_vector_size=100, word2vec_window=5, word2vec_min_count=2,
        word2vec_sg=1, word2vec_epochs=EPOCHS, cv_folds=5, selection_metric="Macro F1",
        inference_definition="Text transformation + class prediction; excludes ROC score calculation",
        learning_curve_sd="Sample SD (ddof=1); CV tuning SD uses ddof=0")
    sheets = {"Test metrics": results, "Class reports": reports, "Recent 2019-2024": recent,
              "Run info": pd.DataFrame(list(info.items()), columns=["setting", "value"])}
    # Save final metrics before the extra learning curve experiment.
    save_workbook(out / "final_results.xlsx", sheets)
    if not skip_learning:
        details = learning_curves(train, best, cv)
        sheets["Learning summary"] = learning_summary(details)
        sheets["Learning details"] = details
        save_workbook(out / "final_results.xlsx", sheets)
    plot_results(out)
    log(f"\nFinished. Outputs: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(GRIDS), default=list(GRIDS))
    parser.add_argument("--reuse-best", type=Path, help="Previous final metrics CSV or final_results.xlsx")
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--skip-learning-curves", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "word2vec_compact_results")
    args = parser.parse_args()
    if args.plots_only:
        plot_results(args.output_dir)
    else:
        # Protect previous outputs, so results from different runs are never mixed.
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error("Output directory is not empty. Choose a new --output-dir or use --plots-only.")
        df = pd.read_csv(ROOT / "Amazon_Reviews_Assignment2.csv")
        with threadpool_limits(limits=1):
            run(df, list(dict.fromkeys(args.models)), args.output_dir,
                args.reuse_best, args.skip_learning_curves)
