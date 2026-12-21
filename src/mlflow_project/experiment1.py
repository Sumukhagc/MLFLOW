from sklearn.datasets import load_wine
import mlflow
import sklearn
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

mlflow.set_tracking_uri("http://localhost:5000")

def load_wine_data():
    df = load_wine()
    X = df.data
    y = df.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test


def build_model(X,y):
    # model params
    n_estimators = 5
    max_depth = 8
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    model.fit(X, y)
    return model

def predict_model(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred

def compute_metrics(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    confusion_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred)
    return {"accuracy": accuracy,"confusion_matrix": confusion_matrix}


if __name__ == "__main__":
    mlflow.set_experiment("mlflow_project")
    with mlflow.start_run():
        X_train, X_test, y_train, y_test = load_wine_data()
        model = build_model(X_train, y_train)
        y_pred = predict_model(model, X_test)
        metrics = compute_metrics(y_test, y_pred)
        print(metrics)
        mlflow.log_metric("Accuracy", metrics["accuracy"])
        mlflow.log_param("n_estimators", model.n_estimators)
        mlflow.log_param("max_depth", model.max_depth)

        # log confusion matrix
        plt.figure(figsize=(10, 10))
        sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="g", xticklabels=True, yticklabels=True)
        plt.title("Classification Report")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.savefig("confusion_matrix.png")

        mlflow.log_artifact("confusion_matrix.png")
        mlflow.log_artifact(__file__)

        # track model and set tags
        mlflow.set_tags({"Author": "Sumukha", "Author_email": "example@sumukha.com"})
        model_info = mlflow.sklearn.log_model(model, "Random forest classifier",
                                              skops_trusted_types=["sklearn.tree._tree.Tree"])
        print(model_info.model_uri)

    model_uri = model_info.model_uri
    model_name = "random-forest"
    mlflow.register_model(model_uri, model_name)

    # from mlflow.client import MlflowClient
    # client = MlflowClient()
    # client.set_registered_model_alias("Random forest classifier", "candidate",1)
    #
