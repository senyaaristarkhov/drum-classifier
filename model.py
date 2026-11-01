from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

models = {
    "logreg": LogisticRegression(max_iter=1000),
    "knn":    KNeighborsClassifier(n_neighbors=5),
    "rf":     RandomForestClassifier(n_estimators=300, random_state=42),
}

def main():
    df = pd.read_csv('features_clap.csv')
    features_columns = [c for c in df.columns if c.startswith('f')]
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    X_train, y_train = train[features_columns], train["label"]
    X_test, y_test = test[features_columns], test["label"]
    result = {}
    trained_models = {}
    for name, model in models.items():
        print(f"Обучение модели: {name}")
        model = make_pipeline(StandardScaler(), model)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        result[name] = acc

        print(f"\n===== {name}: accuracy = {acc:.3f} =====")
        print(classification_report(y_test, pred))

        disp = ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45)
        disp.ax_.set_title(name)
        trained_models[name] = model
    print("\nИтог:")
    for name, acc in result.items():
        print(f"{name:8s} {acc:.3f}")

    plt.show()

if __name__ == "__main__":
    main()