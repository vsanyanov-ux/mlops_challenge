import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, RocCurveDisplay
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import json

def train_and_log():
    # 1. Load Data
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Set MLflow experiment
    mlflow.set_experiment("Iris_Classifier_Experiment")

    with mlflow.start_run() as run:
        # 3. Define Parameters
        params = {
            "n_estimators": 100,
            "max_depth": 3,
            "random_state": 42
        }
        mlflow.log_params(params)

        # 4. Train Model
        clf = RandomForestClassifier(**params)
        clf.fit(X_train, y_train)

        # 5. Evaluate
        y_pred = clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", accuracy)

        # 6. Set Tags (Pro Tip implementation)
        mlflow.set_tag("model_type", "RandomForest")
        mlflow.set_tag("dataset", "Iris")
        mlflow.set_tag("developer", os.environ.get("USERNAME", "anonymous"))
        # Simulating a git commit hash for manual log
        mlflow.set_tag("git_commit", "initial_dev")

        # 7. Log Artifacts
        # Confusion Matrix Plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        plt.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")
        plt.close()

        # Classification Report as JSON
        report = classification_report(y_test, y_pred, output_dict=True)
        with open("classification_report.json", "w") as f:
            json.dump(report, f, indent=4)
        mlflow.log_artifact("classification_report.json")

        # 8. Log Model and Register
        signature = infer_signature(X_train, clf.predict(X_train))
        input_example = X_train.iloc[:5]
        
        # Log the model and register it in the Model Registry
        model_info = mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="iris-model",
            signature=signature,
            input_example=input_example,
            registered_model_name="IrisClassifierFinal"
        )
        
        print(f"Run completed. Accuracy: {accuracy}")
        print(f"Model logged to: {model_info.model_uri}")
        print(f"Model registered as 'IrisClassifierFinal'")

if __name__ == "__main__":
    train_and_log()
