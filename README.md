# 🍽️ BiteBudget — Bangalore Restaurant Price Prediction

**Developed by Pulusu Venkata Naga Varshith**

A machine-learning web application that **predicts the price of a meal at Bangalore restaurants** (regression) and **recommends restaurants that fit a user's budget** (classification + smart filtering), built with Python, scikit-learn, and Streamlit.

> Bangalore has hundreds of areas and thousands of restaurants, and people are often unsure where to eat within their budget. Given an area, cuisine, restaurant type, rating, and group size, BiteBudget predicts the dining expense and discovers suitable restaurants.

---

## Features
- **Price Prediction (Regression):** Estimates the cost for two people based on area, rating, cuisines, restaurant type, and veg/non-veg preference, rounded to realistic Rs 50 increments.
- **Any Group Size Scaling:** Scales the predicted cost to any group size (1 to 50 people) with per-person cost, total bill, an error-adjusted likely range, and a quick group-size comparison table.
- **Price-Band Classification:** Categorizes dining segments into **Budget** (up to Rs 600), **Mid-range** (Rs 601–1,400), **Premium** (Rs 1,401–2,400), and **Luxury** (above Rs 2,400).
- **Budget-Based Restaurant Finder:** Filter and rank restaurants by total group budget, group size, preferred areas, cuisines (strict or flexible matching), restaurant types, veg-only option, minimum rating, and budget utilization. Each recommendation includes a model-backed **value-for-money tag** (*Good value*, *Fair price*, or *Pricey*).
- **Interactive 5-View Streamlit Dashboard:** Includes **Dashboard**, **Price Prediction**, **Restaurant Finder**, **Session Activity History** (with one-click CSV download), and **Model Insights**.

---

## Dataset
`data/Bangalore_Restaurants_Master_1887.csv` — 1,887 hand-collected Bangalore restaurants across 117 localities and 117 cuisines.

| Column | Meaning |
|---|---|
| Name of the restaurant | Restaurant name (excluded from model features to prevent memorization) |
| Area | Locality in Bangalore |
| Rating | Customer rating at the time of collection |
| Cuisine | Comma-separated list of cuisines served |
| restaurant_type | Casual Dining, Quick Bites, Cafe, Resto Bar, Fine Dining, Pub, Microbrewery, Bakery, Dessert Parlor |
| Veg or Non Veg | Veg / Non-Veg |
| Price_Per_2 | **Target** — approximate cost for two people (Rs) |

**Data Cleaning Pipeline (`restaurant_utils.py`):**
- Fixed 2 misaligned rows where the price was accidentally entered into the `Veg or Non Veg` column.
- Dropped 5 rows with missing target prices and removed duplicate `(name, area)` entries.
- Median-imputed 18 missing ratings inside the scikit-learn pipeline to avoid data leakage.
- Standardized inconsistent labels (`Casual dining` → `Casual Dining`, `Continenta` → `Continental`, `Burger` → `Burgers`, etc.), leaving **1,882 clean restaurants**.

---

## Machine Learning Approach
1. **Feature Engineering:** Numeric features (`rating`, `num_cuisines`), one-hot encoded categorical features (`area`, `restaurant_type`, `veg_type` with `min_frequency=5`), and multi-hot binary columns for the **63 most frequent cuisines** (plus `cuisine_Other`).
2. **Leak-Free Pipelines:** All imputation, scaling, polynomial expansion, discretization, and encoding live inside scikit-learn `Pipeline` and `ColumnTransformer` objects fit strictly on training folds.
3. **Regression Models:** Linear Regression, Ridge Regression, Polynomial Regression, Decision Tree Regressor, and KNN Regressor — tuned via 5-fold cross-validation (`neg_mean_absolute_error`) and evaluated on a held-out 20% test split.
4. **Classification Models:** Decision Tree Classifier, KNN Classifier, Naive Bayes (`MultinomialNB`), and Logistic Regression — tuned via 5-fold stratified cross-validation (`f1_macro`).
5. **Chain-Aware Robustness Check:** Evaluated with `GroupShuffleSplit` grouped by restaurant name so multi-branch chains (e.g., Empire, Domino's) never appear in both train and test sets.
6. **Model Constraints:** Built using core classical ML algorithms without XGBoost or Random Forest, by design.

---

## Results (Held-Out Test Set, `random_state = 42`)

### Regression — Price for Two
*(Baseline = always predict median price: Test MAE Rs 696, RMSE Rs 851, R² -0.031)*

| Model | Best Settings | Test MAE (Rs) | Test RMSE (Rs) | Test R² |
|---|---|---|---|---|
| **KNN Regressor** | `k = 3`, distance-weighted | **166** | **267** | **0.899** |
| Decision Tree Regressor | `min_samples_leaf = 3` | 174 | 299 | 0.873 |
| Polynomial Regression | `degree = 2` | 243 | 320 | 0.854 |
| Linear Regression | — | 244 | 321 | 0.853 |
| Ridge Regression | `alpha = 1` | 245 | 321 | 0.853 |

### Classification — Price Band

| Model | Best Settings | Test Accuracy | Test Macro-F1 | Within-1-Band Accuracy |
|---|---|---|---|---|
| **KNN Classifier** | `k = 5`, distance-weighted | **0.854** | **0.841** | **0.995** |
| Logistic Regression | `C = 1` | 0.833 | 0.811 | 0.992 |
| Decision Tree Classifier | `criterion = entropy` | 0.817 | 0.801 | 0.992 |
| Naive Bayes | `alpha = 1.0` | 0.814 | 0.780 | 0.995 |

### Key Takeaways
- **Primary Price Drivers:** Restaurant type (e.g., Fine Dining / Microbrewery vs. Quick Bites) and veg/non-veg status drive price far more than rating alone (rating correlation with price is ~0.17).
- **Why KNN & Trees Outperform Linear Models:** Dining cost depends on non-linear feature combinations (e.g., *Fine Dining + Non-Veg + Italian*), which distance-based and tree-based models capture naturally.
- **Generalization Across Chains:** On the restaurant-name grouped split, KNN Regressor maintains a Test MAE of ~Rs 165 (R² 0.889), confirming performance is not inflated by repeated chain branches.

---

## Group-Size Assumption
The dataset records approximate cost **for two people**. For a group of *n* people, BiteBudget estimates:

$$\text{Per Person} = \frac{\text{Price for Two}}{2}, \qquad \text{Total Bill} = \text{Per Person} \times n$$

Because actual bills vary depending on sharing, starters, and beverages, the app also displays a likely spending range derived from the model's out-of-fold Mean Absolute Error (`± Rs 168` for two).

---

## Project Structure
```text
.
├── app.py                                        # Streamlit web application (BiteBudget UI)
├── restaurant_utils.py                           # Shared cleaning, feature engineering, pipelines & recommender
├── Bangalore_Restaurant_Price_Prediction.ipynb   # End-to-end EDA, model training, tuning & evaluation notebook
├── requirements.txt                              # Python dependencies
├── LICENSE                                       # MIT License
├── README.md                                     # Project documentation
├── data/
│   ├── Bangalore_Restaurants_Master_1887.csv     # Raw hand-collected dataset (1,887 rows)
│   └── restaurants_clean.csv                     # Cleaned dataset with out-of-fold predictions (1,882 rows)
└── models/
    └── meta.json                                 # Best model configs, metrics, vocabularies & UI options
