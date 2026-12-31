"""The model line-up: a logistic baseline, three tree ensembles, an SVM, a neural network and a stack."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC


def preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def _pipe(model):
    return Pipeline([("prep", preprocessor()), ("model", model)])


def build_models(seed: int = 0, fast: bool = False) -> dict:
    """Name -> unfitted pipeline. `fast` shrinks the ensembles for quick tests."""
    trees = 60 if fast else 300
    return {
        "Logistic regression": _pipe(LogisticRegression(max_iter=2000)),
        "Bagging (trees)": _pipe(BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=20), n_estimators=trees // 3,
                                                   random_state=seed, n_jobs=-1)),
        "Random forest": _pipe(RandomForestClassifier(n_estimators=trees, min_samples_leaf=20, max_features="sqrt",
                                                      random_state=seed, n_jobs=-1)),
        "Gradient boosting": _pipe(HistGradientBoostingClassifier(learning_rate=0.05, max_iter=trees, max_leaf_nodes=15,
                                                                  l2_regularization=1.0, early_stopping=True,
                                                                  random_state=seed)),
        "SVM (RBF)": _pipe(CalibratedClassifierCV(SVC(C=1.0, gamma="scale"), method="sigmoid", cv=3, ensemble=False)),
        "Neural network (MLP)": _pipe(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                                                    max_iter=300, random_state=seed)),
        "Stacked ensemble": Pipeline([("prep", preprocessor()), ("model", StackingClassifier(
            estimators=[("rf", RandomForestClassifier(n_estimators=trees // 2, min_samples_leaf=20, random_state=seed, n_jobs=-1)),
                        ("gb", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=trees, max_leaf_nodes=15,
                                                              random_state=seed)),
                        ("lr", LogisticRegression(max_iter=2000))],
            final_estimator=LogisticRegression(max_iter=2000), cv=5, stack_method="predict_proba", n_jobs=-1))]),
    }


SVM_MAX_ROWS = 5000   # SVC training time grows faster than linearly; it is trained on a stratified sample of this size
