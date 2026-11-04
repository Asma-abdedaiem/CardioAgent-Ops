import mlflow
import os
import joblib
from sklearn.metrics import classification_report, recall_score
from sklearn.model_selection import train_test_split

from dataset import load_dataset
from models.decision_tree import get_model as get_dt
from models.svm import get_model as get_svm

DATA_FOLDER = "../../datasets/ourdataset/train"

def train_and_log(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        recall_abnormal = recall_score(y_test, y_pred, pos_label=1)
        report = classification_report(
            y_test, y_pred,
            target_names=["normal", "abnormal"],
            output_dict=True
        )

        mlflow.log_param("model", model_name)
        mlflow.log_metric("recall_abnormal", recall_abnormal)
        mlflow.log_metric("precision_macro", report["macro avg"]["precision"])
        mlflow.log_metric("f1_macro", report["macro avg"]["f1-score"])

        print(f"\n===== {model_name} =====")
        print(f"Recall (abnormal): {recall_abnormal:.3f}")
        print(classification_report(y_test, y_pred, target_names=["normal", "abnormal"]))

        return recall_abnormal, model


if __name__ == "__main__":
    mlflow.set_experiment("cardio-audio-benchmark")

    print("Loading data (MFCC features)...")
    X, y = load_dataset(DATA_FOLDER, feature_type="mfcc")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # Only the two working models for now
    models_to_train = {
        "1_DecisionTree": get_dt(),
        "2_SVM_RBF": get_svm(),
    }

    results = {}
    for name, model in models_to_train.items():
        recall, trained_model = train_and_log(
            model, name, X_train, X_test, y_train, y_test
        )
        results[name] = (recall, trained_model)

    # Select best model by Recall on Abnormal class
    best_name = max(results, key=lambda k: results[k][0])
    best_recall, best_model = results[best_name]

    print("\n" + "="*50)
    print(f">>> BEST MODEL: {best_name}")
    print(f">>> Recall (Abnormal): {best_recall:.3f}")
    print("="*50)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(best_model, "artifacts/best_model.joblib")
    print("Best model saved to artifacts/best_model.joblib")