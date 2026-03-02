import pytest
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import mlflow.pyfunc
import os

# We can either test the latest model from registry or a local artifact
# For the CI pipeline, we'll assume we can load the model from the registry
# In this local test, we'll use a placeholder or check if the registry is accessible

@pytest.fixture
def test_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_test, y_test

def test_model_prediction(test_data):
    X_test, y_test = test_data
    
    # In a real CI, we might fetch from model registry:
    # model = mlflow.pyfunc.load_model(model_uri="models:/IrisClassifierFinal/latest")
    
    # For now, we'll check if the training script produced a model 
    # and maybe do a smoke test if a model uri is provided via env var
    model_uri = os.getenv("MODEL_URI")
    
    if model_uri:
        model = mlflow.pyfunc.load_model(model_uri)
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(y_test)
        assert predictions.shape[0] == X_test.shape[0]
        # Basic performance threshold
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_test, predictions)
        assert acc > 0.8  # Expect decent performance on Iris
    else:
        pytest.skip("MODEL_URI not set, skipping integration test")

def test_data_consistency(test_data):
    X_test, _ = test_data
    assert not X_test.isnull().values.any()
    assert X_test.shape[1] == 4  # Iris features
