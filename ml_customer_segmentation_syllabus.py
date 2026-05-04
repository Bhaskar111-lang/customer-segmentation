"""Machine Learning syllabus project for customer segmentation.

This script keeps the project aligned with the requested topics:
Python, NumPy, Pandas, Matplotlib, regression, classification, KNN,
feature selection, regularization, cross validation, imbalanced data,
categorical/missing value handling, PCA, SVD, t-SNE, K-Means, SVM,
Decision Tree, and Random Forest.
"""

from pathlib import Path
import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "ml_plots"
PLOT_DIR.mkdir(exist_ok=True)


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(PLOT_DIR / name, dpi=160, bbox_inches="tight")
    plt.close()


def load_customer_level_data():
    rfm = pd.read_csv(BASE_DIR / "Customer_Trans_RFM_Analysis.csv")
    address = pd.read_csv(BASE_DIR / "CustomerAddress_Cleaned.csv")

    customer = (
        rfm.groupby("customer_id")
        .agg(
            recency=("recency", "min"),
            frequency=("frequency", "max"),
            monetary=("monetary", "max"),
            profit=("Profit", "sum"),
            avg_list_price=("list_price", "mean"),
            avg_standard_cost=("standard_cost", "mean"),
            age=("Age", "first"),
            tenure=("tenure", "first"),
            bike_purchases_3y=("past_3_years_bike_related_purchases", "first"),
            rfm_score=("rfm_score", "first"),
            rank=("rank", "first"),
            gender=("gender", "first"),
            job_industry_category=("job_industry_category", "first"),
            wealth_segment=("wealth_segment", "first"),
            owns_car=("owns_car", "first"),
            customer_title=("customer_title", "first"),
            detail_cust_title=("detail_cust_title", "first"),
        )
        .reset_index()
    )

    customer = customer.merge(
        address[["customer_id", "state", "property_valuation"]],
        on="customer_id",
        how="left",
    )

    numeric_cols = [
        "recency",
        "frequency",
        "monetary",
        "profit",
        "avg_list_price",
        "avg_standard_cost",
        "age",
        "tenure",
        "bike_purchases_3y",
        "rfm_score",
        "rank",
        "property_valuation",
    ]
    for col in numeric_cols:
        customer[col] = pd.to_numeric(customer[col], errors="coerce")

    threshold = customer["monetary"].quantile(0.75)
    customer["high_value_customer"] = (customer["monetary"] >= threshold).astype(int)
    customer["value_group"] = np.where(
        customer["high_value_customer"].eq(1), "High value", "Regular value"
    )
    return customer


def exploratory_plots(customer):
    plt.figure(figsize=(8, 4.8))
    order = customer["customer_title"].value_counts().index
    sns.countplot(data=customer, y="customer_title", order=order, palette="Set2")
    plt.title("Customer Segment Distribution")
    plt.xlabel("Number of customers")
    plt.ylabel("RFM segment")
    save_plot("01_customer_segment_distribution.png")

    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=customer,
        x="recency",
        y="monetary",
        hue="value_group",
        size="frequency",
        sizes=(25, 180),
        alpha=0.75,
        palette=["#4c78a8", "#f58518"],
    )
    plt.title("Recency vs Monetary Value")
    plt.xlabel("Days since last purchase")
    plt.ylabel("Total spend")
    save_plot("02_recency_vs_monetary.png")

    plt.figure(figsize=(9, 6))
    corr_cols = [
        "recency",
        "frequency",
        "monetary",
        "profit",
        "age",
        "tenure",
        "bike_purchases_3y",
        "property_valuation",
    ]
    corr = customer[corr_cols].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=0.5)
    plt.title("Correlation Heatmap for Feature Selection")
    save_plot("03_correlation_heatmap.png")


def build_preprocessor(customer):
    feature_cols = [
        "recency",
        "frequency",
        "avg_list_price",
        "avg_standard_cost",
        "age",
        "tenure",
        "bike_purchases_3y",
        "property_valuation",
        "gender",
        "job_industry_category",
        "wealth_segment",
        "owns_car",
        "state",
    ]
    numeric_features = [c for c in feature_cols if customer[c].dtype != "object"]
    categorical_features = [c for c in feature_cols if customer[c].dtype == "object"]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", make_one_hot_encoder()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ]
    )
    return feature_cols, numeric_features, categorical_features, preprocessor


def regression_models(customer, feature_cols, preprocessor):
    X = customer[feature_cols]
    y = customer["monetary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.01, max_iter=5000),
        "KNN Regression": KNeighborsRegressor(n_neighbors=7),
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        cv_mse_scores = cross_val_score(
            pipe,
            X,
            y,
            cv=5,
            scoring="neg_mean_squared_error",
        )
        rows.append(
            {
                "model": name,
                "rmse": rmse,
                "r2_score": r2_score(y_test, pred),
                "cv_rmse": np.sqrt(-cv_mse_scores).mean(),
            }
        )
        fitted[name] = pipe

    linear_pred = fitted["Linear Regression"].predict(X_test)
    plt.figure(figsize=(6.5, 5))
    sns.scatterplot(x=y_test, y=linear_pred, alpha=0.65, color="#4c78a8")
    low, high = y_test.min(), y_test.max()
    plt.plot([low, high], [low, high], color="#e45756", linewidth=2)
    plt.title("Linear Regression: Actual vs Predicted Monetary Value")
    plt.xlabel("Actual monetary value")
    plt.ylabel("Predicted monetary value")
    save_plot("04_linear_regression_actual_vs_predicted.png")

    poly_data = customer[["frequency", "monetary"]].dropna()
    X_freq = poly_data[["frequency"]]
    y_money = poly_data["monetary"]
    poly_pipe = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression()),
        ]
    )
    poly_pipe.fit(X_freq, y_money)
    x_line = np.linspace(X_freq.min().iloc[0], X_freq.max().iloc[0], 150).reshape(-1, 1)
    y_line = poly_pipe.predict(x_line)
    plt.figure(figsize=(7, 4.8))
    sns.scatterplot(data=poly_data, x="frequency", y="monetary", alpha=0.35)
    plt.plot(x_line, y_line, color="#e45756", linewidth=3)
    plt.title("Polynomial Regression: Frequency vs Monetary")
    plt.xlabel("Purchase frequency")
    plt.ylabel("Monetary value")
    save_plot("05_polynomial_regression_frequency.png")

    return pd.DataFrame(rows).sort_values("rmse")


def classification_models(customer, feature_cols, preprocessor):
    X = customer[feature_cols]
    y = customer["high_value_customer"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(kernel="rbf", class_weight="balanced", probability=True),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight="balanced",
        ),
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "f1_score": f1_score(y_test, pred),
                "cv_f1": cross_val_score(pipe, X, y, cv=5, scoring="f1").mean(),
            }
        )
        fitted[name] = pipe

    logistic_pred = fitted["Logistic Regression"].predict(X_test)
    cm = confusion_matrix(y_test, logistic_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Regular value", "High value"]
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix: Logistic Regression")
    save_plot("06_logistic_confusion_matrix.png")

    results = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
    plot_df = results.melt(
        id_vars="model", value_vars=["precision", "recall", "f1_score"]
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_df, x="model", y="value", hue="variable", palette="Set2")
    plt.ylim(0, 1)
    plt.title("Classification Metrics by Model")
    plt.xlabel("")
    plt.ylabel("Score")
    plt.xticks(rotation=20, ha="right")
    save_plot("07_classification_model_comparison.png")

    k_values = list(range(1, 26, 2))
    train_scores, cv_scores = [], []
    for k in k_values:
        pipe = Pipeline(
            [("prep", preprocessor), ("model", KNeighborsClassifier(n_neighbors=k))]
        )
        pipe.fit(X_train, y_train)
        train_scores.append(pipe.score(X_train, y_train))
        cv_scores.append(cross_val_score(pipe, X, y, cv=5, scoring="accuracy").mean())
    plt.figure(figsize=(7, 4.8))
    plt.plot(k_values, train_scores, marker="o", label="Training accuracy")
    plt.plot(k_values, cv_scores, marker="s", label="Cross-val accuracy")
    plt.title("Bias-Variance Tradeoff with KNN")
    plt.xlabel("Number of neighbors")
    plt.ylabel("Accuracy")
    plt.legend()
    save_plot("08_knn_bias_variance.png")

    transformed = preprocessor.fit_transform(X)
    selector = SelectKBest(score_func=f_classif, k=min(10, transformed.shape[1]))
    selector.fit(transformed, y)
    feature_names = preprocessor.get_feature_names_out()
    selected = (
        pd.DataFrame(
            {
                "feature": feature_names[selector.get_support()],
                "score": selector.scores_[selector.get_support()],
            }
        )
        .sort_values("score", ascending=False)
        .head(10)
    )
    plt.figure(figsize=(8, 4.8))
    sns.barplot(data=selected, y="feature", x="score", palette="viridis")
    plt.title("Feature Selection: Top ANOVA Scores")
    plt.xlabel("ANOVA F-score")
    plt.ylabel("")
    save_plot("09_feature_selection_scores.png")

    rf = fitted["Random Forest"].named_steps["model"]
    importances = pd.DataFrame(
        {"feature": feature_names, "importance": rf.feature_importances_}
    ).sort_values("importance", ascending=False).head(10)
    plt.figure(figsize=(8, 4.8))
    sns.barplot(data=importances, y="feature", x="importance", palette="mako")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("")
    save_plot("10_random_forest_feature_importance.png")

    grid = GridSearchCV(
        Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))]),
        param_grid={"model__C": [0.01, 0.1, 1, 10]},
        cv=5,
        scoring="f1",
    )
    grid.fit(X_train, y_train)

    random_search = RandomizedSearchCV(
        Pipeline(
            [
                ("prep", preprocessor),
                ("model", RandomForestClassifier(random_state=42, class_weight="balanced")),
            ]
        ),
        param_distributions={
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_split": [2, 5, 10],
        },
        n_iter=6,
        cv=3,
        scoring="f1",
        random_state=42,
    )
    random_search.fit(X_train, y_train)

    class_balance = y.value_counts().rename(index={0: "Regular value", 1: "High value"})
    plt.figure(figsize=(5.5, 4))
    sns.barplot(x=class_balance.index, y=class_balance.values, palette=["#4c78a8", "#f58518"])
    plt.title("Class Balance Before Resampling")
    plt.xlabel("")
    plt.ylabel("Number of customers")
    save_plot("11_class_balance.png")

    train_df = X_train.copy()
    train_df["target"] = y_train.values
    majority = train_df[train_df["target"] == 0]
    minority = train_df[train_df["target"] == 1]
    minority_up = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=42,
    )
    majority_down = resample(
        majority,
        replace=False,
        n_samples=len(minority),
        random_state=42,
    )
    sampling_summary = pd.DataFrame(
        {
            "method": ["Original", "Oversampling", "Downsampling", "Class weighting"],
            "regular_class_count": [
                len(majority),
                len(majority),
                len(majority_down),
                len(majority),
            ],
            "high_value_class_count": [
                len(minority),
                len(minority_up),
                len(minority),
                len(minority),
            ],
        }
    )

    logistic_report = classification_report(
        y_test,
        logistic_pred,
        target_names=["Regular value", "High value"],
        output_dict=True,
    )
    tuning_summary = {
        "grid_search_best_params": grid.best_params_,
        "grid_search_best_f1": grid.best_score_,
        "random_search_best_params": random_search.best_params_,
        "random_search_best_f1": random_search.best_score_,
        "logistic_report": logistic_report,
    }

    return results, selected, sampling_summary, tuning_summary


def regularization_plot(customer):
    features = [
        "recency",
        "frequency",
        "profit",
        "avg_list_price",
        "avg_standard_cost",
        "age",
        "tenure",
        "bike_purchases_3y",
        "property_valuation",
    ]
    data = customer[features + ["monetary"]].dropna()
    X = StandardScaler().fit_transform(data[features])
    y = data["monetary"]
    ridge = Ridge(alpha=10).fit(X, y)
    lasso = Lasso(alpha=0.1, max_iter=5000).fit(X, y)
    coef_df = pd.DataFrame(
        {
            "feature": features,
            "ridge": ridge.coef_,
            "lasso": lasso.coef_,
        }
    ).melt(id_vars="feature", var_name="model", value_name="coefficient")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=coef_df, x="coefficient", y="feature", hue="model", palette="Set2")
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Regularization: Ridge vs Lasso Coefficients")
    plt.xlabel("Coefficient value")
    plt.ylabel("")
    save_plot("12_regularization_coefficients.png")


def clustering_and_dimensionality(customer):
    cluster_features = ["recency", "frequency", "monetary", "profit", "age", "tenure"]
    cluster_data = customer[cluster_features].dropna()
    scaled = StandardScaler().fit_transform(cluster_data)

    inertias = []
    k_range = range(2, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(scaled)
        inertias.append(km.inertia_)
    plt.figure(figsize=(7, 4.8))
    plt.plot(list(k_range), inertias, marker="o", color="#4c78a8")
    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    save_plot("13_kmeans_elbow_method.png")

    best_k = 4
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled)

    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(scaled)
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=pca_xy[:, 0], y=pca_xy[:, 1], hue=labels, palette="Set2", s=55)
    plt.title("PCA View of K-Means Customer Segments")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    save_plot("14_pca_kmeans_segments.png")

    sample_size = min(900, len(scaled))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(scaled), size=sample_size, replace=False)
    tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=42)
    tsne_xy = tsne.fit_transform(scaled[sample_idx])
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        x=tsne_xy[:, 0],
        y=tsne_xy[:, 1],
        hue=labels[sample_idx],
        palette="Set2",
        s=45,
    )
    plt.title("t-SNE View of Customer Segments")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    save_plot("15_tsne_customer_segments.png")

    svd = TruncatedSVD(n_components=2, random_state=42)
    svd.fit(scaled)
    dimensionality_summary = pd.DataFrame(
        {
            "method": ["PCA component 1", "PCA component 2", "SVD component 1", "SVD component 2"],
            "explained_variance_ratio": [
                pca.explained_variance_ratio_[0],
                pca.explained_variance_ratio_[1],
                svd.explained_variance_ratio_[0],
                svd.explained_variance_ratio_[1],
            ],
        }
    )
    return dimensionality_summary


def main():
    customer = load_customer_level_data()
    exploratory_plots(customer)
    feature_cols, _, _, preprocessor = build_preprocessor(customer)
    regression_summary = regression_models(customer, feature_cols, preprocessor)
    classification_summary, selected, sampling_summary, tuning_summary = classification_models(
        customer, feature_cols, preprocessor
    )
    regularization_plot(customer)
    dimensionality_summary = clustering_and_dimensionality(customer)

    print("\nMachine Learning Customer Segmentation Project")
    print("=" * 50)
    print(f"Customer-level rows: {len(customer):,}")
    print(f"Plots saved to: {PLOT_DIR}")
    print("\nRegression summary:")
    print(regression_summary.round(3).to_string(index=False))
    print("\nClassification summary:")
    print(classification_summary.round(3).to_string(index=False))
    print("\nSelected features:")
    print(selected.round(3).to_string(index=False))
    print("\nImbalanced data handling summary:")
    print(sampling_summary.to_string(index=False))
    print("\nHyperparameter tuning:")
    print(tuning_summary["grid_search_best_params"], round(tuning_summary["grid_search_best_f1"], 3))
    print(tuning_summary["random_search_best_params"], round(tuning_summary["random_search_best_f1"], 3))
    print("\nPCA/SVD summary:")
    print(dimensionality_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
