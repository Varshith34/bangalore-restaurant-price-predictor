"""
train_models.py - runs the whole BiteBudget training pipeline as a normal Python script.

Usage (from the project folder, with the virtual environment active):
    python train_models.py

It cleans the data, trains and tunes every regression / classification model with
cross-validation, prints the comparison tables, saves the charts into ./figures/ and
(re)creates   data/restaurants_clean.csv   and   models/meta.json   for the Streamlit app.
(The notebook with the explanations is Bangalore_Restaurant_Price_Prediction.ipynb.)
"""
import builtins
import itertools
import os

import matplotlib
matplotlib.use("Agg")                       # save charts to files instead of opening windows
import matplotlib.pyplot as _plt

os.makedirs("figures", exist_ok=True)
_fig_no = itertools.count(1)


def _save_instead_of_show(*args, **kwargs):
    _plt.savefig(f"figures/figure_{next(_fig_no):02d}.png", dpi=120, bbox_inches="tight")
    _plt.close("all")


_plt.show = _save_instead_of_show


def display(obj):                           # notebook's display() -> plain print
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


builtins.display = display

if __name__ == "__main__":
    # ---------------- step 1 ----------------
    import json, os, time, warnings
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                                 f1_score, mean_absolute_error, mean_squared_error, r2_score)
    from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit, KFold, RandomizedSearchCV,
                                         StratifiedKFold, cross_val_predict, cross_val_score,
                                         train_test_split)

    from restaurant_utils import (BAND_LABELS, BAND_TEXT, BAND_TO_CODE, CLF_FAMILY, CLF_MODELS,
                                  RANDOM_STATE, REG_FAMILY, REG_MODELS, build_classifier,
                                  build_cuisine_vocab, build_regressor, clean_params,
                                  load_and_clean, make_features, make_user_row, predict_band,
                                  recommend_restaurants, round10, round50, scale_for_group,
                                  train_final_models)

    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid")
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 160)

    # ---------------- step 2 ----------------
    DATA_PATH = "data/Bangalore_Restaurants_Master_1887.csv"

    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        try:                                   # Google Colab: upload the CSV from your computer
            from google.colab import files
            uploaded = files.upload()          # pick Bangalore_Restaurants_Master_1887.csv
            os.replace(list(uploaded)[0], DATA_PATH)
        except ImportError:
            raise FileNotFoundError(f"Put the CSV at {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    print("Shape:", raw.shape)
    display(raw.head())
    display(raw.isna().sum().to_frame("missing values"))

    # ---------------- step 3 ----------------
    display(raw[pd.to_numeric(raw["Veg or Non Veg"], errors="coerce").notna()])   # price typed in the wrong column
    display(raw[raw["Price_Per_2"].isna() & pd.to_numeric(raw["Veg or Non Veg"], errors="coerce").isna()])  # truly missing price
    print(raw["restaurant_type"].value_counts())

    # ---------------- step 4 ----------------
    df, report = load_and_clean(DATA_PATH)
    print(json.dumps(report, indent=2))
    print()
    print("Veg / Non-Veg :", df["veg_type"].value_counts().to_dict())
    print("Restaurant types:", df["restaurant_type"].value_counts().to_dict())
    display(df.head())

    # ---------------- step 5 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    sns.histplot(df["price_for_two"], bins=40, kde=True, ax=ax[0], color="#e07a5f")
    ax[0].set_title("Price for two (Rs) - distribution"); ax[0].set_xlabel("Price for two")
    order = df.groupby("restaurant_type")["price_for_two"].median().sort_values().index
    sns.boxplot(data=df, y="restaurant_type", x="price_for_two", order=order, ax=ax[1], color="#81b29a")
    ax[1].set_title("Price for two by restaurant type"); ax[1].set_ylabel("")
    plt.tight_layout(); plt.show()

    # ---------------- step 6 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    area_stats = df.groupby("area")["price_for_two"].agg(["median", "count"])
    area_stats = area_stats[area_stats["count"] >= 10].sort_values("median", ascending=False)
    sns.barplot(x=area_stats["median"].head(12), y=area_stats.index[:12], ax=ax[0], color="#3d405b")
    ax[0].set_title("12 priciest areas (median price for two, areas with 10+ restaurants)"); ax[0].set_ylabel("")
    sns.boxplot(data=df, x="veg_type", y="price_for_two", ax=ax[1], palette=["#81b29a", "#e07a5f"])
    ax[1].set_title("Veg vs Non-Veg"); ax[1].set_xlabel("")
    plt.tight_layout(); plt.show()

    # ---------------- step 7 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    sns.scatterplot(data=df, x="rating", y="price_for_two", alpha=0.35, ax=ax[0], color="#3d405b")
    ax[0].set_title(f"Rating vs price (correlation = {df['rating'].corr(df['price_for_two']):.2f})")
    band_counts = df["price_band"].value_counts().reindex(BAND_LABELS)
    sns.barplot(x=band_counts.index, y=band_counts.values, ax=ax[1], color="#f2cc8f")
    ax[1].set_title("Price bands (classification target)"); ax[1].set_ylabel("restaurants")
    plt.tight_layout(); plt.show()
    print(BAND_TEXT)

    # ---------------- step 8 ----------------
    vocab = build_cuisine_vocab(df, min_count=10)
    X = make_features(df, vocab)
    y = df["price_for_two"]
    print(len(vocab), "cuisines in the vocabulary;", X.shape[1], "raw feature columns")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("Train:", X_train.shape, " Test:", X_test.shape)
    display(X.head(3))

    # ---------------- step 9 ----------------
    def regression_scores(model, Xa, ya):
        p = model.predict(Xa)
        return mean_absolute_error(ya, p), mean_squared_error(ya, p) ** 0.5, r2_score(ya, p)

    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    b_mae, b_rmse, b_r2 = regression_scores(baseline, X_test, y_test)
    print(f"Baseline (median price): MAE = Rs {b_mae:.0f}, RMSE = Rs {b_rmse:.0f}, R2 = {b_r2:.3f}")

    # ---------------- step 10 ----------------
    N_ITER = 12
    HEAVY = {"SVR", "SVC", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost"}   # -> randomized search

    REG_SPACES = {
        "Linear Regression":       {},
        "Ridge Regression":        {"model__alpha": [0.1, 1, 5, 10, 30]},
        "Lasso Regression":        {"model__alpha": [0.01, 0.1, 1, 5, 10]},
        "ElasticNet":              {"model__alpha": [0.01, 0.1, 1, 5], "model__l1_ratio": [0.2, 0.5, 0.8]},
        "Polynomial Regression":   {"prep__num__poly__degree": [2, 3, 4, 5]},
        "KNN Regressor":           {"model__n_neighbors": [3, 5, 7, 10, 15, 20],
                                    "model__weights": ["uniform", "distance"]},
        "SVR":                     {"model__C": [10, 100, 1000, 3000], "model__gamma": ["scale", 0.01, 0.03, 0.1],
                                    "model__epsilon": [10, 50, 100]},
        "Decision Tree Regressor": {"model__max_depth": [4, 6, 8, 10, 12, None],
                                    "model__min_samples_leaf": [1, 3, 5, 10]},
        "Random Forest":           {"model__n_estimators": [200, 400], "model__max_depth": [None, 12, 20],
                                    "model__min_samples_leaf": [1, 2, 3, 5], "model__max_features": ["sqrt", 0.5, 1.0]},
        "AdaBoost":                {"model__n_estimators": [50, 100, 200, 300],
                                    "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
                                    "model__loss": ["linear", "square"]},
        "Gradient Boosting":       {"model__n_estimators": [200, 400, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                                    "model__max_depth": [3, 4, 6], "model__subsample": [0.7, 1.0],
                                    "model__min_samples_leaf": [1, 3, 5]},
        "XGBoost":                 {"model__n_estimators": [200, 400, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                                    "model__max_depth": [3, 5, 7], "model__subsample": [0.7, 1.0],
                                    "model__colsample_bytree": [0.6, 0.8, 1.0], "model__reg_lambda": [1, 5, 10]},
    }


    def tune(name, pipe, space, cv, scoring):
        if not space or name not in HEAVY:
            return GridSearchCV(pipe, space or {}, cv=cv, scoring=scoring, n_jobs=-1)
        return RandomizedSearchCV(pipe, space, n_iter=N_ITER, cv=cv, scoring=scoring,
                                  n_jobs=-1, random_state=RANDOM_STATE)

    # ---------------- step 11 ----------------
    reg_fitted, reg_params, reg_searches, reg_rows = {}, {}, {}, []

    def settings_text(params):
        return str(params) if params else "-"

    for name, space in REG_SPACES.items():
        if name not in REG_MODELS:
            print(f"Skipping {name} (library not installed: pip install xgboost)")
            continue
        default_cv = -cross_val_score(build_regressor(name, {}, vocab), X_train, y_train, cv=cv,
                                      scoring="neg_mean_absolute_error", n_jobs=-1).mean()
        t0 = time.perf_counter()
        gs = tune(name, build_regressor(name, {}, vocab), space, cv, "neg_mean_absolute_error").fit(X_train, y_train)
        secs = time.perf_counter() - t0
        best = gs.best_estimator_
        mae, rmse, r2 = regression_scores(best, X_test, y_test)
        reg_fitted[name], reg_searches[name] = best, gs
        reg_params[name] = clean_params(gs.best_params_)
        reg_rows.append({"Family": REG_FAMILY[name], "Model": name, "Best settings": settings_text(reg_params[name]),
                         "Default CV MAE": default_cv, "Tuned CV MAE": -gs.best_score_,
                         "CV std": gs.cv_results_["std_test_score"][gs.best_index_],
                         "Train MAE": mean_absolute_error(y_train, best.predict(X_train)),
                         "Test MAE": mae, "Test RMSE": rmse, "Test R2": r2, "Time (s)": secs})
        print(f"done: {name:25s} tuned CV MAE {-gs.best_score_:7.1f}   test MAE {mae:7.1f}   ({secs:.0f}s)")

    # ---------------- step 12 ----------------
    top3 = list(pd.DataFrame(reg_rows).sort_values("Tuned CV MAE")["Model"].head(3))
    members = [[n, reg_params[n]] for n in top3]
    print("Ensemble members:", top3)

    for ens in ["Voting Regressor", "Stacking Regressor"]:
        params = {"members": members}
        model = build_regressor(ens, params, vocab)
        t0 = time.perf_counter()
        cv_scores = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        model.fit(X_train, y_train)
        secs = time.perf_counter() - t0
        mae, rmse, r2 = regression_scores(model, X_test, y_test)
        reg_fitted[ens], reg_params[ens] = model, params
        reg_rows.append({"Family": "Ensemble", "Model": ens, "Best settings": "members: " + ", ".join(top3),
                         "Default CV MAE": np.nan, "Tuned CV MAE": cv_scores.mean(), "CV std": cv_scores.std(),
                         "Train MAE": mean_absolute_error(y_train, model.predict(X_train)),
                         "Test MAE": mae, "Test RMSE": rmse, "Test R2": r2, "Time (s)": secs})

    reg_results = pd.DataFrame(reg_rows).sort_values("Tuned CV MAE").reset_index(drop=True)
    display(reg_results.round(3))

    # ---------------- step 13 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(17, 6))
    order = reg_results["Model"]
    sns.barplot(data=reg_results, y="Model", x="Test MAE", hue="Family", order=order, dodge=False, ax=ax[0])
    ax[0].axvline(b_mae, color="red", ls="--", label="baseline"); ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Test MAE by model and family (lower is better)"); ax[0].set_ylabel("")

    cmp = reg_results.dropna(subset=["Default CV MAE"]).melt(
        id_vars="Model", value_vars=["Default CV MAE", "Tuned CV MAE"], var_name="setting", value_name="CV MAE")
    sns.barplot(data=cmp, y="Model", x="CV MAE", hue="setting", ax=ax[1], order=[m for m in order if m in set(cmp["Model"])])
    ax[1].set_title("Effect of hyper-parameter tuning (5-fold CV MAE)"); ax[1].set_ylabel("")
    plt.tight_layout(); plt.show()

    # ---------------- step 14 ----------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    gs = reg_searches["Polynomial Regression"]
    degrees = [p["prep__num__poly__degree"] for p in gs.cv_results_["params"]]
    ax[0].plot(degrees, -gs.cv_results_["mean_test_score"], marker="o", color="#3d405b", label="polynomial")
    ax[0].axhline(-reg_searches["Linear Regression"].best_score_, color="red", ls="--", label="linear (degree 1)")
    ax[0].legend(); ax[0].set_title("Polynomial degree vs CV MAE"); ax[0].set_xlabel("degree")

    gs = reg_searches["KNN Regressor"]
    res = pd.DataFrame(gs.cv_results_["params"]); res["mae"] = -gs.cv_results_["mean_test_score"]
    for w, g in res.groupby("model__weights"):
        ax[1].plot(g["model__n_neighbors"], g["mae"], marker="o", label=w)
    ax[1].set_title("KNN: k vs CV MAE"); ax[1].set_xlabel("k"); ax[1].legend()

    gs = reg_searches["Gradient Boosting"]
    res = pd.DataFrame(gs.cv_results_["params"]); res["mae"] = -gs.cv_results_["mean_test_score"]
    sns.scatterplot(data=res, x="model__n_estimators", y="mae", hue="model__learning_rate", size="model__max_depth",
                    palette="viridis", ax=ax[2])
    ax[2].set_title("Gradient Boosting: random search trials"); ax[2].set_xlabel("n_estimators"); ax[2].set_ylabel("CV MAE")
    plt.tight_layout(); plt.show()

    # ---------------- step 15 ----------------
    best_reg_name = reg_results.loc[0, "Model"]           # chosen by tuned CV MAE, not by the test set
    best_reg = reg_fitted[best_reg_name]
    pred = best_reg.predict(X_test)
    print("Best regressor:", best_reg_name, "->", reg_results.loc[0, "Best settings"])

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].scatter(y_test, pred, alpha=0.4, color="#3d405b")
    lim = [0, max(y_test.max(), pred.max()) + 100]
    ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Actual price for two"); ax[0].set_ylabel("Predicted")
    ax[0].set_title(f"{best_reg_name}: actual vs predicted")
    sns.histplot(pred - y_test, bins=40, ax=ax[1], color="#e07a5f")
    ax[1].set_title("Prediction error (predicted - actual)"); ax[1].set_xlabel("Rs")
    plt.tight_layout(); plt.show()

    # ---------------- step 16 ----------------
    err = pd.DataFrame({"band": df.loc[X_test.index, "price_band"], "abs_error": (pred - y_test).abs()})
    display(err.groupby("band")["abs_error"].agg(["count", "mean"]).reindex(BAND_LABELS).round(0)
            .rename(columns={"mean": "mean abs error (Rs)"}))

    # ---------------- step 17 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    for a, name in zip(ax, ["Random Forest", "Gradient Boosting"]):
        est = reg_fitted[name]
        names = est.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(est.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False).head(12)
        sns.barplot(x=imp.values, y=imp.index, ax=a, color="#3d405b")
        a.set_title(f"Top 12 features - {name}"); a.set_xlabel("importance")
    plt.tight_layout(); plt.show()

    # ---------------- step 18 ----------------
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
                          .split(X, y, groups=df["name"]))
    for name in ["Linear Regression", best_reg_name]:
        m = build_regressor(name, reg_params[name], vocab).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        mae, rmse, r2 = regression_scores(m, X.iloc[te_idx], y.iloc[te_idx])
        print(f"{name:26s} unseen restaurant names -> MAE Rs {mae:.0f}, R2 {r2:.3f}")

    # ---------------- step 19 ----------------
    best_cfg = build_regressor(best_reg_name, reg_params[best_reg_name], vocab)
    oof = cross_val_predict(best_cfg, X, y, cv=cv, n_jobs=-1)
    df["predicted_price_for_two"] = (np.round(oof / 10) * 10).astype(int)
    reg_mae = float(mean_absolute_error(y, oof))
    print(f"Out-of-fold MAE on all {len(df)} restaurants: Rs {reg_mae:.0f}")
    display(df[["name", "area", "price_for_two", "predicted_price_for_two"]].head(8))

    # ---------------- step 20 ----------------
    y_code = df["price_band"].map(BAND_TO_CODE)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_code, test_size=0.2, random_state=RANDOM_STATE, stratify=y_code)
    cv_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    CLF_SPACES = {
        "Logistic Regression":      {"model__C": [0.1, 1, 10, 100]},
        "KNN Classifier":           {"model__n_neighbors": [3, 5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]},
        "Naive Bayes":              {"model__alpha": [0.1, 0.5, 1.0, 2.0, 5.0]},
        "SVC":                      {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.1],
                                     "model__class_weight": [None, "balanced"]},
        "Decision Tree Classifier": {"model__max_depth": [4, 6, 8, 10, None], "model__min_samples_leaf": [1, 3, 5, 10],
                                     "model__criterion": ["gini", "entropy"]},
        "Random Forest":            {"model__n_estimators": [200, 400], "model__max_depth": [None, 12, 20],
                                     "model__min_samples_leaf": [1, 2, 3], "model__max_features": ["sqrt", 0.5],
                                     "model__class_weight": [None, "balanced"]},
        "AdaBoost":                 {"model__n_estimators": [50, 100, 200, 300],
                                     "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0]},
        "Gradient Boosting":        {"model__n_estimators": [100, 200, 300], "model__learning_rate": [0.03, 0.05, 0.1],
                                     "model__max_depth": [3, 4, 5], "model__subsample": [0.7, 1.0]},
        "XGBoost":                  {"model__n_estimators": [200, 400, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                                     "model__max_depth": [3, 5, 7], "model__subsample": [0.7, 1.0],
                                     "model__colsample_bytree": [0.6, 0.8, 1.0], "model__reg_lambda": [1, 5, 10]},
    }


    def classification_scores(model, Xa, ya):
        p = model.predict(Xa)
        return (accuracy_score(ya, p), f1_score(ya, p, average="macro"), np.mean(np.abs(p - ya.values) <= 1))

    # ---------------- step 21 ----------------
    clf_fitted, clf_params, clf_searches, clf_rows = {}, {}, {}, []

    for name, space in CLF_SPACES.items():
        if name not in CLF_MODELS:
            print(f"Skipping {name} (library not installed: pip install xgboost)")
            continue
        default_cv = cross_val_score(build_classifier(name, {}, vocab), Xc_train, yc_train, cv=cv_c,
                                     scoring="f1_macro", n_jobs=-1).mean()
        t0 = time.perf_counter()
        gs = tune(name, build_classifier(name, {}, vocab), space, cv_c, "f1_macro").fit(Xc_train, yc_train)
        secs = time.perf_counter() - t0
        best = gs.best_estimator_
        acc, f1m, within1 = classification_scores(best, Xc_test, yc_test)
        clf_fitted[name], clf_searches[name] = best, gs
        clf_params[name] = clean_params(gs.best_params_)
        clf_rows.append({"Family": CLF_FAMILY[name], "Model": name, "Best settings": settings_text(clf_params[name]),
                         "Default CV F1": default_cv, "Tuned CV F1": gs.best_score_,
                         "CV std": gs.cv_results_["std_test_score"][gs.best_index_],
                         "Train accuracy": accuracy_score(yc_train, best.predict(Xc_train)),
                         "Test accuracy": acc, "Test macro-F1": f1m, "Within-1-band acc.": within1, "Time (s)": secs})
        print(f"done: {name:25s} tuned CV F1 {gs.best_score_:.3f}   test accuracy {acc:.3f}   ({secs:.0f}s)")

    # ---------------- step 22 ----------------
    top3_c = list(pd.DataFrame(clf_rows).sort_values("Tuned CV F1", ascending=False)["Model"].head(3))
    members_c = [[n, clf_params[n]] for n in top3_c]
    print("Ensemble members:", top3_c)

    for ens in ["Voting Classifier", "Stacking Classifier"]:
        params = {"members": members_c}
        model = build_classifier(ens, params, vocab)
        t0 = time.perf_counter()
        cv_scores = cross_val_score(model, Xc_train, yc_train, cv=cv_c, scoring="f1_macro", n_jobs=-1)
        model.fit(Xc_train, yc_train)
        secs = time.perf_counter() - t0
        acc, f1m, within1 = classification_scores(model, Xc_test, yc_test)
        clf_fitted[ens], clf_params[ens] = model, params
        clf_rows.append({"Family": "Ensemble", "Model": ens, "Best settings": "members: " + ", ".join(top3_c),
                         "Default CV F1": np.nan, "Tuned CV F1": cv_scores.mean(), "CV std": cv_scores.std(),
                         "Train accuracy": accuracy_score(yc_train, model.predict(Xc_train)),
                         "Test accuracy": acc, "Test macro-F1": f1m, "Within-1-band acc.": within1, "Time (s)": secs})

    clf_results = pd.DataFrame(clf_rows).sort_values("Tuned CV F1", ascending=False).reset_index(drop=True)
    display(clf_results.round(3))

    # ---------------- step 23 ----------------
    fig, ax = plt.subplots(1, 2, figsize=(17, 6))
    order = clf_results["Model"]
    sns.barplot(data=clf_results, y="Model", x="Test macro-F1", hue="Family", order=order, dodge=False, ax=ax[0])
    ax[0].set_title("Test macro-F1 by model and family (higher is better)"); ax[0].set_ylabel(""); ax[0].legend(fontsize=8, loc="lower right")
    cmp = clf_results.dropna(subset=["Default CV F1"]).melt(
        id_vars="Model", value_vars=["Default CV F1", "Tuned CV F1"], var_name="setting", value_name="CV macro-F1")
    sns.barplot(data=cmp, y="Model", x="CV macro-F1", hue="setting", ax=ax[1], order=[m for m in order if m in set(cmp["Model"])])
    ax[1].set_title("Effect of hyper-parameter tuning (5-fold CV macro-F1)"); ax[1].set_ylabel("")
    plt.tight_layout(); plt.show()

    # ---------------- step 24 ----------------
    best_clf_name = clf_results.loc[0, "Model"]            # chosen by tuned CV macro-F1, not by the test set
    best_clf = clf_fitted[best_clf_name]
    p = best_clf.predict(Xc_test)
    print("Best classifier:", best_clf_name, "->", clf_results.loc[0, "Best settings"], "\n")
    print(classification_report(yc_test, p, target_names=BAND_LABELS))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(yc_test, p, display_labels=BAND_LABELS, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_clf_name} - confusion matrix"); plt.xticks(rotation=30); plt.tight_layout(); plt.show()

    # ---------------- step 25 ----------------
    def records(table):
        t = table.copy(); t["Best settings"] = t["Best settings"].astype(str)
        return json.loads(t.to_json(orient="records"))

    meta = {
        "n_restaurants": int(len(df)),
        "cuisine_vocab": vocab,
        "regressor":  {"name": best_reg_name, "params": reg_params[best_reg_name]},
        "classifier": {"name": best_clf_name, "params": clf_params[best_clf_name]},
        "reg_mae": reg_mae,
        "baseline": {"MAE": float(b_mae), "RMSE": float(b_rmse), "R2": float(b_r2)},
        "regression_results": records(reg_results),
        "classification_results": records(clf_results),
        "options": {
            "areas": sorted(df["area"].unique()),
            "restaurant_types": sorted(df["restaurant_type"].unique()),
            "cuisines": sorted({c for s in df["cuisine"] for c in s.split(", ")}),
        },
        "band_text": BAND_TEXT,
    }
    os.makedirs("models", exist_ok=True)
    df.to_csv("data/restaurants_clean.csv", index=False)
    with open("models/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    final_reg, final_clf = train_final_models(df, meta)
    print("Saved data/restaurants_clean.csv and models/meta.json")
    print("Final regressor :", best_reg_name)
    print("Final classifier:", best_clf_name)

    # ---------------- step 26 ----------------
    sample = make_user_row("Koramangala 5th Block", 4.3, ["North Indian", "Chinese"], "Casual Dining", "Non-Veg")
    price_for_two = round50(float(final_reg.predict(make_features(sample, vocab))[0]))
    band = predict_band(final_clf, make_features(sample, vocab))[0]
    print(f"Casual Dining, North Indian + Chinese, Koramangala 5th Block, rating 4.3")
    print(f"Predicted price for two: Rs {price_for_two}   |   predicted band: {band} ({BAND_TEXT[band]})\n")

    for n in [2, 3, 5, 6, 10]:
        r = scale_for_group(price_for_two, n, reg_mae)
        print(f"{n:>2} persons -> per person Rs {int(r['per_person']):>5} | total Rs {int(r['total']):>6} "
              f"(likely Rs {round10(r['low'])} - {round10(r['high'])})")

    # ---------------- step 27 ----------------
    recs = recommend_restaurants(df, total_budget=4000, persons=5,
                                 areas=["HSR Layout", "BTM Layout 2nd Stage", "Koramangala 5th Block"],
                                 cuisines=["North Indian"], types=["Casual Dining"],
                                 min_rating=4.0, top_n=8)
    cols = ["name", "area", "cuisine", "rating", "est_per_person", "est_total_bill", "value_tag", "match_score"]
    display(recs[cols])

    # ---------------- step 28 ----------------
    # Another example: veg-only, small group, any area
    recs = recommend_restaurants(df, total_budget=1200, persons=3, veg_only=True,
                                 cuisines=["South Indian"], min_rating=4.2, top_n=8)
    display(recs[["name", "area", "cuisine", "rating", "est_per_person", "est_total_bill", "value_tag", "match_score"]])

    # ---------------- step 29 ----------------
    try:
        import shutil
        from google.colab import files
        shutil.make_archive("project_outputs", "zip", ".", "models")
        shutil.copy("data/restaurants_clean.csv", "restaurants_clean.csv")
        files.download("project_outputs.zip")      # contains models/meta.json
        files.download("restaurants_clean.csv")
        files.download("restaurant_utils.py")
    except ImportError:
        print("Not running in Colab - files are already in data/ and models/.")
    print("\nAll done. Now run:  streamlit run app.py")
