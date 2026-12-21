import pandas as pd
from matplotlib import pyplot as plt
from sklearn.datasets import load_breast_cancer
import mlflow
import sklearn
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt


mlflow.set_tracking_uri("http://localhost:5000")


def predict_model(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred

def compute_metrics(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    confusion_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred)
    return {"accuracy": accuracy,"confusion_matrix": confusion_matrix}

if __name__=="__main__":
    mlflow.set_experiment("mlflow_project")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

    model = RandomForestClassifier()
    params = {"n_estimators": [10,20,30,40,50],"max_depth":[10,20,30,40,50]}
    grid_cv = GridSearchCV(model,params,cv=5,n_jobs=-1,scoring="accuracy")
    mlflow.set_experiment('breast-cancer-rf-hp')
    with mlflow.start_run() as parent_run:
        grid_cv.fit(X_train, y_train)
        for i in range(len(grid_cv.cv_results_['params'])):
            with mlflow.start_run(nested=True) as child_run:
                mlflow.log_params(grid_cv.cv_results_["params"][i])
                mlflow.log_param("Accuracy",grid_cv.cv_results_["mean_test_score"][i])
        best_params = grid_cv.best_params_
        best_estimator = grid_cv.best_estimator_
        best_score = grid_cv.best_score_

        mlflow.log_params(best_params)
        mlflow.log_metric("Best model accuracy", best_score)

        # log training data
        train_df = X_train.copy()
        train_df["target"] = y_train
        train_df = mlflow.data.from_pandas(train_df)
        mlflow.log_input(train_df,"training")

        test_df = X_test.copy()
        test_df["target"] = y_test
        test_df = mlflow.data.from_pandas(test_df)
        mlflow.log_input(test_df,"testing")

        # log source code
        mlflow.log_artifact(__file__)

        # log best model
        mlflow.sklearn.log_model(grid_cv.best_estimator_,"random_forest",skops_trusted_types = ["sklearn.tree._tree.Tree"])

        # set tag
        mlflow.set_tag("Author","Sumukha")
