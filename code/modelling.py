"""FM · Tuning, ablasi, pelatihan akhir dan evaluasi pada test."""


import json
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from IPython.display import display
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits


from .acquisition import (
    CLASS_IDS, CLASS_NAMES, CPU_THREADS, DATASETS, MODEL_COLORS, SEED,
    SOURCE_LABELS, SPLITS, acquire, plot_acquisition, prepare_output,
)
from .enhancement import PREPROCESSING
from .features import CODE_HASH, FEATURE_GROUPS, FEATURE_NAMES, feature_matrix, write_feature_names
from .segmentation import plot_pipeline


SVM_GRID = {"clf__C": [4, 16, 64], "clf__gamma": [0.002, 0.006, 0.018]}
XGB_DISTRIBUTIONS = {
    "max_depth": randint(3, 8),
    "n_estimators": randint(250, 551),
    "learning_rate": loguniform(0.03, 0.10),
}
N_XGB_TRIALS = 10

model_templates = {
    "SVM": Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=SEED)),
        ]
    ),
    "XGBoost": xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASS_IDS),
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=CPU_THREADS,
        verbosity=0,
        subsample=0.8,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_alpha=0.01,
        reg_lambda=1.5,
    ),
}


def training_weights(rows):
    class_weights = compute_sample_weight("balanced", rows["label_id"].to_numpy())
    source_counts = rows["source"].value_counts()
    source_weights = len(rows) / (
        len(source_counts) * rows["source"].map(source_counts).to_numpy()
    )
    weights = class_weights * source_weights
    return weights / weights.mean()


def fit_model(template, params, X, rows):
    model = clone(template).set_params(**params)
    weights = training_weights(rows)
    weight_key = "clf__sample_weight" if isinstance(model, Pipeline) else "sample_weight"
    with threadpool_limits(limits=CPU_THREADS):
        model.fit(X, rows["label_id"].to_numpy(), **{weight_key: weights})
    return model


def macro_f1(truth, predictions):
    return float(
        f1_score(truth, predictions, labels=CLASS_IDS, average="macro", zero_division=0)
    )


def tune_models(out, X_train, train_rows, X_val, val_rows):
    candidates_by_model = {
        "SVM": list(ParameterGrid(SVM_GRID)),
        "XGBoost": list(
            ParameterSampler(XGB_DISTRIBUTIONS, n_iter=N_XGB_TRIALS, random_state=SEED)
        ),
    }
    search_rows = []
    best_params = {}
    best_val_predictions = {}
    y_val = val_rows["label_id"].to_numpy()

    for name, candidates in candidates_by_model.items():
        print(
            f"\n{name} | {len(candidates)} kandidat | Seleksi pada validasi gabungan",
            flush=True,
        )
        best_score = -np.inf
        for trial, sampled_params in enumerate(candidates, start=1):
            params = {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in sampled_params.items()
            }
            description = ", ".join(f"{key}={value:.5g}" for key, value in params.items())
            print(f"  [{trial:02d}/{len(candidates):02d}] {description}", flush=True)
            started = perf_counter()
            model = fit_model(model_templates[name], params, X_train, train_rows)
            predictions = model.predict(X_val)
            score = macro_f1(y_val, predictions)
            elapsed = perf_counter() - started
            search_rows.append(
                {
                    "model": name,
                    "trial": trial,
                    "macro_f1_val": score,
                    "seconds": elapsed,
                    "params": json.dumps(params, sort_keys=True),
                }
            )
            pd.DataFrame(search_rows).to_csv(out.tables / "model_search_val.csv", index=False)
            print(f"     Macro F1 val {score:.4f} | {elapsed:.1f} detik", flush=True)
            if score > best_score:
                best_score = score
                best_params[name] = params
                best_val_predictions[name] = predictions
        print(f"  Terpilih {best_params[name]} | Macro F1 val {best_score:.4f}", flush=True)

    search_table = pd.DataFrame(search_rows)
    display(search_table.sort_values(["model", "macro_f1_val"], ascending=[True, False]))
    (out.root / "selected_configuration.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "preprocessing": PREPROCESSING,
                "parameters": best_params,
                "class_names": CLASS_NAMES,
                "feature_names": FEATURE_NAMES,
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "code_hash": CODE_HASH,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, (name, rows) in zip(axes, search_table.groupby("model", sort=False)):
        ax.scatter(rows["trial"], rows["macro_f1_val"], color=MODEL_COLORS[name])
        winner = rows.loc[rows["macro_f1_val"].idxmax()]
        ax.scatter(
            winner["trial"],
            winner["macro_f1_val"],
            marker="*",
            s=180,
            color="#252525",
            label="Terpilih",
        )
        ax.set(title=name, xlabel="Kandidat", ylabel="Macro F1 validasi", xticks=rows["trial"])
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.suptitle("Pencarian hyperparameter pada validasi gabungan")
    out.save_figure(fig, "05_hyperparameter_search_val.png")

    return best_params, best_val_predictions


def ablate_features(out, X_train, train_rows, X_val, val_rows, best_params, best_val_predictions):
    y_val = val_rows["label_id"].to_numpy()
    full_columns = np.arange(len(FEATURE_NAMES))
    feature_subsets = {"full": full_columns}
    for group, columns in FEATURE_GROUPS.items():
        feature_subsets[f"without_{group}"] = np.setdiff1d(full_columns, columns)
        feature_subsets[f"only_{group}"] = columns

    ablation_rows = []
    for name, template in model_templates.items():
        full_score = macro_f1(y_val, best_val_predictions[name])
        for subset, columns in feature_subsets.items():
            if subset == "full":
                predictions = best_val_predictions[name]
            else:
                print(f"[Ablasi val] {name} | {subset} | {len(columns)} fitur", flush=True)
                model = fit_model(template, best_params[name], X_train[:, columns], train_rows)
                predictions = model.predict(X_val[:, columns])
            score = macro_f1(y_val, predictions)
            class_scores = f1_score(
                y_val, predictions, labels=CLASS_IDS, average=None, zero_division=0
            )
            ablation_rows.append(
                {
                    "model": name,
                    "subset": subset,
                    "n_features": len(columns),
                    "split": "val",
                    "macro_f1": score,
                    "delta_vs_full": score - full_score,
                    **{f"f1_{label}": value for label, value in zip(CLASS_NAMES, class_scores)},
                }
            )
            print(f"  Macro F1 {score:.4f} | Δ vs full {score-full_score:+.4f}", flush=True)

    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv(out.tables / "feature_ablation_val.csv", index=False)
    display(ablation)

    labels = {"full": "Semua fitur"}
    labels.update({f"without_{group}": f"Tanpa {group}" for group in FEATURE_GROUPS})
    labels.update({f"only_{group}": f"Hanya {group}" for group in FEATURE_GROUPS})
    order = [
        "full",
        *[f"without_{g}" for g in FEATURE_GROUPS],
        *[f"only_{g}" for g in FEATURE_GROUPS],
    ]
    plot_data = ablation.pivot(index="subset", columns="model", values="macro_f1").loc[order]
    plot_data = plot_data.rename(index=labels)[list(model_templates)]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    plot_data.iloc[::-1].plot.barh(
        ax=ax, color=[MODEL_COLORS[name] for name in plot_data.columns]
    )
    ax.set(
        title="Ablasi kelompok fitur pada validasi gabungan",
        xlabel="Macro F1",
        ylabel="",
        xlim=(0, 1),
    )
    ax.grid(axis="x", alpha=0.2)
    out.save_figure(fig, "06_feature_ablation_val.png")

    return ablation


def evaluate_test(out, model_name, train_scope, test_scope, rows, predictions, n_train):
    truth = rows["label_id"].to_numpy()
    scenario = (
        f"combined_on_{test_scope}"
        if train_scope == "combined" and test_scope != "combined"
        else train_scope
    )
    tag = f"{model_name.lower()}_{scenario}"
    per_class = f1_score(
        truth, predictions, labels=CLASS_IDS, average=None, zero_division=0
    )
    metrics = {
        "model": model_name,
        "scenario": scenario,
        "train_scope": train_scope,
        "test_scope": test_scope,
        "split": "test",
        "n_train": n_train,
        "n_test": len(rows),
        "macro_f1": macro_f1(truth, predictions),
        **{f"f1_{name}": score for name, score in zip(CLASS_NAMES, per_class)},
    }
    prediction_rows = rows[["path", "sha256", "source", "label"]].copy()
    prediction_rows = prediction_rows.rename(columns={"label": "true_label"})
    prediction_rows["predicted_label"] = np.asarray(CLASS_NAMES)[predictions.astype(int)]
    prediction_rows["model"] = model_name
    prediction_rows["scenario"] = scenario

    report = classification_report(
        truth,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(out.tables / f"classification_{tag}.csv")
    cm_counts = confusion_matrix(truth, predictions, labels=CLASS_IDS)
    cm_normalized = confusion_matrix(truth, predictions, labels=CLASS_IDS, normalize="true")
    pd.DataFrame(cm_counts, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        out.tables / f"confusion_{tag}.csv", index_label="true_label"
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    for ax, values, title, fmt in (
        (axes[0], cm_counts, "Jumlah gambar", "d"),
        (axes[1], cm_normalized, "Proporsi per kelas aktual", ".1%"),
    ):
        display_cm = ConfusionMatrixDisplay(values, display_labels=CLASS_NAMES)
        display_cm.plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=fmt, xticks_rotation=20
        )
        ax.set(title=title, xlabel="Prediksi", ylabel="Aktual")
    train_title = SOURCE_LABELS.get(train_scope, "Gabungan")
    test_title = SOURCE_LABELS.get(test_scope, "Gabungan")
    fig.suptitle(
        f"{model_name} | Latih {train_title} · Test {test_title} | Macro F1 {metrics['macro_f1']:.4f}"
    )
    out.save_figure(fig, f"confusion_{tag}.png", show=test_scope == "combined")
    print(
        f"[Test] {model_name} | {scenario} | n={len(rows):,} | Macro F1 {metrics['macro_f1']:.4f}",
        flush=True,
    )
    return metrics, prediction_rows


def fit_and_test(out, X_train, train_rows, X_val, val_rows, X_test, test_rows, best_params):
    X_final = np.concatenate([X_train, X_val], axis=0)
    final_train_rows = pd.concat([train_rows, val_rows], ignore_index=True)

    if set(final_train_rows["sha256"]) & set(test_rows["sha256"]):
        raise RuntimeError("Ada gambar identik pada data latih akhir dan test.")

    evaluation_rows = []
    all_predictions = []


    def record(*args):
        metrics, predictions = evaluate_test(out, *args)
        evaluation_rows.append(metrics)
        all_predictions.append(predictions)


    for train_scope in ("combined", *DATASETS):
        train_mask = (
            np.ones(len(final_train_rows), dtype=bool)
            if train_scope == "combined"
            else final_train_rows["source"].eq(train_scope).to_numpy()
        )
        train_subset = final_train_rows.loc[train_mask]
        for model_name, template in model_templates.items():
            print(
                f"[Fit akhir] {model_name} | {train_scope} | {len(train_subset):,} gambar train + val",
                flush=True,
            )
            fitted = fit_model(
                template, best_params[model_name], X_final[train_mask], train_subset
            )
            joblib.dump(fitted, out.models / f"{model_name.lower()}_{train_scope}.joblib")
            if train_scope == "combined":
                predictions = fitted.predict(X_test)
                record(
                    model_name,
                    train_scope,
                    "combined",
                    test_rows,
                    predictions,
                    len(train_subset),
                )
                for source in DATASETS:
                    mask = test_rows["source"].eq(source).to_numpy()
                    record(
                        model_name,
                        train_scope,
                        source,
                        test_rows.loc[mask],
                        predictions[mask],
                        len(train_subset),
                    )
            else:
                mask = test_rows["source"].eq(train_scope).to_numpy()
                record(
                    model_name,
                    train_scope,
                    train_scope,
                    test_rows.loc[mask],
                    fitted.predict(X_test[mask]),
                    len(train_subset),
                )

    test_performance = pd.DataFrame(evaluation_rows)
    test_performance.to_csv(out.tables / "test_performance.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        out.tables / "test_predictions.csv", index=False
    )
    display(test_performance)

    return test_performance


def write_report(out, raw_manifest, manifest, counts, best_params, test_performance):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for ax, source in zip(axes, DATASETS):
        rows = test_performance.loc[test_performance["test_scope"].eq(source)]
        scores = rows.pivot(index="model", columns="train_scope", values="macro_f1")
        scores = scores.loc[list(model_templates), [source, "combined"]]
        scores.columns = ["Latih satu sumber", "Latih gabungan"]
        scores.plot.bar(ax=ax, color=["#73859a", "#285c9f"], rot=0)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
        ax.set(
            title=f"Test {SOURCE_LABELS[source]}", xlabel="", ylabel="Macro F1", ylim=(0, 1.1)
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Perbandingan model pada test yang sama per sumber")
    out.save_figure(fig, "07_test_comparison_by_source.png")

    pooled = test_performance.loc[test_performance["scenario"].eq("combined")].set_index(
        "model"
    )
    class_f1 = pooled[[f"f1_{name}" for name in CLASS_NAMES]].T
    class_f1.index = CLASS_NAMES
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    class_f1.plot.bar(ax=ax, color=[MODEL_COLORS[name] for name in class_f1.columns], rot=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    ax.set(title="F1 per kelas pada test gabungan", xlabel="Kelas", ylabel="F1", ylim=(0, 1.1))
    ax.grid(axis="y", alpha=0.2)
    out.save_figure(fig, "08_class_f1_combined_test.png")

    summary = [
        "# Ringkasan eksperimen AESFERM",
        f"Manifest awal {len(raw_manifest):,} gambar. Manifest bersih {len(manifest):,} gambar.",
        "Tuning dan ablasi memakai split validasi. Model akhir di-fit pada train + validasi dan dinilai pada test resmi setelah penyaringan.",
        "## Jumlah sampel per split",
        counts.groupby("split").sum().reindex(SPLITS).to_string(),
        "## Hyperparameter terpilih",
        json.dumps(best_params, indent=2),
        "## Hasil test",
        test_performance.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
    ]
    (out.root / "REPORT.md").write_text("\n\n".join(summary) + "\n", encoding="utf-8")
    print(f"Output Kaggle: {out.root}")
    print(
        f"Grafik: {len(list(out.figures.glob('*.png')))} PNG | Model akhir: {len(list(out.models.glob('*.joblib')))}"
    )


def main():
    out, env = prepare_output()

    raw_manifest, manifest, counts, excluded = acquire(out)
    plot_acquisition(out, manifest, counts, excluded)

    plot_pipeline(out, manifest)

    write_feature_names(out)
    X_train, train_rows = feature_matrix("train", manifest, out, env, raw_manifest)
    X_val, val_rows = feature_matrix("val", manifest, out, env, raw_manifest)

    best_params, val_predictions = tune_models(out, X_train, train_rows, X_val, val_rows)

    ablation = ablate_features(out, X_train, train_rows, X_val, val_rows, best_params, val_predictions)

    X_test, test_rows = feature_matrix("test", manifest, out, env, raw_manifest)
    test_performance = fit_and_test(out, X_train, train_rows, X_val, val_rows, X_test, test_rows, best_params)

    write_report(out, raw_manifest, manifest, counts, best_params, test_performance)


if __name__ == "__main__":
    main()
