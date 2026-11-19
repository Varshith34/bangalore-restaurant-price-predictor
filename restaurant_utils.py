"""
restaurant_utils.py
Shared code for the Bangalore Restaurant Price Prediction project.
Used by both the training notebook and the Streamlit app, so cleaning,
feature building and the recommender behave identically in both places.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, OneHotEncoder,
                                   PolynomialFeatures, StandardScaler)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
NUM_COLS = ["rating", "num_cuisines"]
CAT_COLS = ["area", "restaurant_type", "veg_type"]

BAND_LABELS = ["Budget", "Mid-range", "Premium", "Luxury"]
BAND_EDGES = [0, 600, 1400, 2400, np.inf]          # price for two, in rupees
BAND_TEXT = {
    "Budget": "up to Rs 600 for two",
    "Mid-range": "Rs 601 - 1,400 for two",
    "Premium": "Rs 1,401 - 2,400 for two",
    "Luxury": "above Rs 2,400 for two",
}

CUISINE_FIXES = {
    "Continenta": "Continental", "Burger": "Burgers", "Kebab": "Kebabs",
    "BBQ": "Barbecue", "Pan Asian": "Pan-Asian", "Arabic": "Arabian",
}
AREA_FIXES = {
    "Sanjaynagar": "Sanjay Nagar", "Attibele vicinity": "Attibele",
    "Brookefield, Whitefield": "Brookefield", "Hoodi, Whitefield": "Hoodi",
}
TYPE_FIXES = {"Casual dining": "Casual Dining", "Bar & Kitchen": "Resto Bar"}
VEG_FIXES = {"Veg": "Veg", "Nonveg": "Non-Veg", "Non-Veg": "Non-Veg",
             "Non Veg": "Non-Veg"}


# ----------------------------------------------------------------------------
# 1. Cleaning
# ----------------------------------------------------------------------------
def _clean_cuisines(text):
    items = []
    for c in str(text).split(","):
        c = CUISINE_FIXES.get(c.strip().strip(".").strip(), c.strip().strip(".").strip())
        if c and c not in items:
            items.append(c)
    return ", ".join(items)


def load_and_clean(path):
    """Read the raw CSV and return (clean_df, report_dict)."""
    raw = pd.read_csv(path)
    df = raw.rename(columns={
        "Name of the restaurant": "name", "Area": "area", "Rating": "rating",
        "Cuisine": "cuisine", "restaurant_type": "restaurant_type",
        "Veg or Non Veg": "veg_type", "Price_Per_2": "price_for_two",
    }).copy()
    report = {"raw_rows": len(df)}

    for c in ["name", "area", "cuisine", "restaurant_type", "veg_type"]:
        df[c] = df[c].astype(str).str.strip()

    # Rows where the price was typed into the Veg/Non-Veg column
    price_in_veg = pd.to_numeric(df["veg_type"], errors="coerce")
    shifted = price_in_veg.notna()
    report["misaligned_rows_fixed"] = int(shifted.sum())
    df.loc[shifted, "price_for_two"] = price_in_veg[shifted]
    df.loc[shifted, "veg_type"] = "Non-Veg"      # both are biryani chains

    df["veg_type"] = df["veg_type"].map(VEG_FIXES)
    df["restaurant_type"] = df["restaurant_type"].replace(TYPE_FIXES)
    df["area"] = df["area"].replace(AREA_FIXES)
    df["cuisine"] = df["cuisine"].apply(_clean_cuisines)

    report["rating_missing"] = int(df["rating"].isna().sum())
    before = len(df)
    df = df.dropna(subset=["price_for_two", "veg_type"])        # target must exist
    report["rows_dropped_no_price"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates(subset=["name", "area"])
    report["duplicates_dropped"] = before - len(df)

    df["num_cuisines"] = df["cuisine"].str.split(", ").str.len()
    df["price_band"] = pd.cut(df["price_for_two"], BAND_EDGES,
                              labels=BAND_LABELS, include_lowest=True).astype(str)
    df = df.reset_index(drop=True)
    report["clean_rows"] = len(df)
    return df, report


# ----------------------------------------------------------------------------
# 2. Features
# ----------------------------------------------------------------------------
def build_cuisine_vocab(df, min_count=10):
    counts = Counter(c for s in df["cuisine"] for c in s.split(", "))
    return sorted(c for c, n in counts.items() if n >= min_count)


def cuisine_columns(vocab):
    return ["cuisine_" + c for c in vocab] + ["cuisine_Other"]


def make_features(df, vocab):
    """Turn the clean dataframe (or one user-input row) into model features."""
    lists = df["cuisine"].str.split(", ")
    X = pd.DataFrame(index=df.index)
    X["rating"] = df["rating"].astype(float)
    X["num_cuisines"] = lists.str.len()
    X["area"] = df["area"]
    X["restaurant_type"] = df["restaurant_type"]
    X["veg_type"] = df["veg_type"]
    for c in vocab:
        X["cuisine_" + c] = lists.apply(lambda l, c=c: int(c in l))
    X["cuisine_Other"] = lists.apply(lambda l: int(any(x not in vocab for x in l)))
    return X


def make_user_row(area, rating, cuisines, restaurant_type, veg_type):
    return pd.DataFrame([{
        "area": area, "rating": float(rating), "cuisine": ", ".join(cuisines),
        "restaurant_type": restaurant_type, "veg_type": veg_type,
    }])


# ----------------------------------------------------------------------------
# 3. Pipelines
# ----------------------------------------------------------------------------
def make_preprocessor(kind, vocab):
    """kind: 'linear' | 'poly' | 'tree' | 'knn' | 'nb'"""
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=5, sparse_output=False)
    binary = cuisine_columns(vocab)
    impute = ("impute", SimpleImputer(strategy="median"))

    if kind in ("linear", "knn"):
        num = Pipeline([impute, ("scale", StandardScaler())])
        parts = [("num", num, NUM_COLS)]
    elif kind == "poly":
        num = Pipeline([impute, ("scale", StandardScaler()),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False))])
        parts = [("num", num, NUM_COLS)]
    elif kind == "tree":
        parts = [("num", Pipeline([impute]), NUM_COLS)]
    elif kind == "nb":      # Naive Bayes needs non-negative features
        rating = Pipeline([impute, ("bins", KBinsDiscretizer(
            n_bins=5, encode="onehot-dense", strategy="uniform"))])
        parts = [("rating", rating, ["rating"]),
                 ("n_cuis", "passthrough", ["num_cuisines"])]
    else:
        raise ValueError(kind)

    parts += [("cat", onehot, CAT_COLS), ("cuis", "passthrough", binary)]
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


def make_pipeline(kind, estimator, vocab):
    return Pipeline([("prep", make_preprocessor(kind, vocab)), ("model", estimator)])


# ----------------------------------------------------------------------------
# 4. Group-size scaling
# ----------------------------------------------------------------------------
def scale_for_group(price_for_two, persons, mae=0.0):
    """Cost-for-two -> per-person and total for any group size.
    Assumption: each person spends about half of the cost-for-two figure."""
    per_person = price_for_two / 2.0
    total = per_person * persons
    pad = mae / 2.0 * persons
    return {"per_person": per_person, "total": total,
            "low": max(total - pad, 0.0), "high": total + pad}


def round10(x):
    return int(round(x / 10.0) * 10)


def round50(x):
    """Restaurant prices are listed in steps of Rs 50, so predictions are rounded the same way."""
    return int(round(x / 50.0) * 50)


# ----------------------------------------------------------------------------
# 5. Recommender
# ----------------------------------------------------------------------------
def recommend_restaurants(df, total_budget, persons, areas=None, cuisines=None,
                          types=None, veg_only=False, min_rating=0.0,
                          strict_cuisine=False, budget_floor=0.5, top_n=10):
    """Filter by what the user fixed, then rank by a match score.

    total_budget : total amount the group wants to spend (Rs)
    persons      : number of people
    budget_floor : ignore places cheaper than this share of the budget
                   (0.5 = skip anything under half the budget)
    """
    per_person = total_budget / persons
    max_for_two = per_person * 2
    min_for_two = max_for_two * budget_floor

    d = df.copy()
    d["rating_f"] = d["rating"].fillna(d["rating"].median())
    m = d["price_for_two"].between(min_for_two, max_for_two)
    m &= d["rating_f"] >= min_rating
    if areas:
        m &= d["area"].isin(areas)
    if types:
        m &= d["restaurant_type"].isin(types)
    if veg_only:
        m &= d["veg_type"] == "Veg"

    if cuisines:
        wanted = set(cuisines)
        d["cuisine_match"] = d["cuisine"].apply(
            lambda s: len(wanted & set(s.split(", "))) / len(wanted))
        if strict_cuisine:
            m &= d["cuisine_match"] > 0
    else:
        d["cuisine_match"] = 1.0

    d = d[m].copy()
    if d.empty:
        return d

    rating_score = ((d["rating_f"] - 3.0) / 2.0).clip(0, 1)
    budget_fit = 1 - (1 - d["price_for_two"] / max_for_two).abs()
    d["match_score"] = (0.5 * rating_score + 0.3 * d["cuisine_match"]
                        + 0.2 * budget_fit).round(3)

    # Value-for-money tag from the regression model's out-of-fold prediction
    if "predicted_price_for_two" in d.columns:
        ratio = d["price_for_two"] / d["predicted_price_for_two"]
        d["value_tag"] = np.select([ratio <= 0.85, ratio <= 1.15],
                                   ["Good value", "Fair price"], "Pricey")

    d["est_total_bill"] = (d["price_for_two"] / 2 * persons).round().astype(int)
    d["est_per_person"] = (d["price_for_two"] / 2).round().astype(int)
    return d.sort_values(["match_score", "rating_f"], ascending=False).head(top_n)


# ----------------------------------------------------------------------------
# 6. Model registry (so the app can rebuild the exact same models)
# ----------------------------------------------------------------------------
def build_regressor(name, params, vocab):
    p = dict(params or {})
    if name == "Linear Regression":
        return make_pipeline("linear", LinearRegression(), vocab)
    if name == "Ridge Regression":
        return make_pipeline("linear", Ridge(**p), vocab)
    if name == "Polynomial Regression":
        pipe = make_pipeline("poly", LinearRegression(), vocab)
        pipe.set_params(prep__num__poly__degree=int(p.get("degree", 2)))
        return pipe
    if name == "Decision Tree Regressor":
        return make_pipeline("tree", DecisionTreeRegressor(random_state=RANDOM_STATE, **p), vocab)
    if name == "KNN Regressor":
        return make_pipeline("knn", KNeighborsRegressor(**p), vocab)
    raise ValueError("Unknown regressor: " + name)


def build_classifier(name, params, vocab):
    p = dict(params or {})
    if name == "Decision Tree Classifier":
        return make_pipeline("tree", DecisionTreeClassifier(random_state=RANDOM_STATE, **p), vocab)
    if name == "KNN Classifier":
        return make_pipeline("knn", KNeighborsClassifier(**p), vocab)
    if name == "Naive Bayes":
        return make_pipeline("nb", MultinomialNB(**p), vocab)
    if name == "Logistic Regression":
        return make_pipeline("linear", LogisticRegression(max_iter=3000, **p), vocab)
    raise ValueError("Unknown classifier: " + name)


def clean_params(best_params):
    """GridSearchCV gives 'model__n_neighbors' / 'prep__num__poly__degree';
    convert to plain {'n_neighbors': 3} / {'degree': 2} for saving as JSON."""
    out = {}
    for k, v in best_params.items():
        key = "degree" if k.endswith("poly__degree") else k.split("__", 1)[1]
        out[key] = v.item() if hasattr(v, "item") else v
    return out


def train_final_models(df, meta):
    """Fit the chosen regressor and classifier on ALL clean data."""
    vocab = meta["cuisine_vocab"]
    X = make_features(df, vocab)
    reg = build_regressor(meta["regressor"]["name"], meta["regressor"]["params"], vocab)
    clf = build_classifier(meta["classifier"]["name"], meta["classifier"]["params"], vocab)
    reg.fit(X, df["price_for_two"])
    clf.fit(X, df["price_band"])
    return reg, clf
