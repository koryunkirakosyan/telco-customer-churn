import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main() -> None:
    # 1. Կարդում ենք տվյալները և նախապատրաստում սյունակների տիպերը
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"])

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # 2. Բաժանում ենք Train (80%) և Test (20%) մասերի՝ պահպանելով դասերի հարաբերակցությունը
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Առանձնացնում ենք թվային և կատեգորիկ հատկանիշները
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [col for col in X.columns if col not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    # 4. Հավաքում ենք մեկ միասնական Pipeline՝ դասերի կշռումով
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    # 5. Ուսուցանում ենք մոդելը միայն Train մասի վրա և գնահատում Test մասի վրա
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]

    threshold = 0.35
    y_pred = (y_proba >= threshold).astype(int)

    print(f"Threshold: {threshold}")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()