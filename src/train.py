from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    # 1. Տվյալների ընթերցում և սկզբնական մաքրում
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"])

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # 2. Train / Test բաժանում
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Նախապատրաստման Pipeline (ներառյալ StandardScaler թվային սյունակների համար)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [col for col in X.columns if col not in num_cols]

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    # 4. Համեմատվող մոդելների ցանկը
    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    threshold = 0.35
    fitted_pipelines: dict[str, Pipeline] = {}

    print(f"Model Comparison (Threshold = {threshold}):\n")
    print(f"{'Model':<22} {'ROC-AUC':<10} {'Precision(1)':<14} {'Recall(1)':<12} {'F1(1)':<10}")
    print("-" * 70)

    # 5. Ամեն մոդելի համար հավաքում ենք նույն Pipeline-ը և գնահատում
    for name, classifier in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        roc_auc = roc_auc_score(y_test, y_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"{name:<22} {roc_auc:<10.4f} {precision:<14.4f} {recall:<12.4f} {f1:<10.4f}")

    # 6. Կարևոր հատկանիշների դիտում լավագույն մոդելի (GradientBoosting) համար
    best_model_name = "GradientBoosting"
    best_pipeline = fitted_pipelines[best_model_name]

    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = best_pipeline.named_steps["classifier"].feature_importances_

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .head(10)
    )

    print(f"\nTop 10 Most Important Features ({best_model_name}):")
    print(importance_df.to_string(index=False))

    # 7. Վերջնական Pipeline-ի պահպանում joblib ֆայլում
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "churn_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"\nSaved best model to: {model_path}")


if __name__ == "__main__":
    main()