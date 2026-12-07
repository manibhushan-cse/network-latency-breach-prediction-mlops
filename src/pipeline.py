from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import FunctionTransformer
from .features import FeatureEngineer, MODEL_FEATURES

def build_pipeline(estimator):
    numeric = MODEL_FEATURES
    preprocess = ColumnTransformer(
        [("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric)],
        remainder="drop"
    )
    return Pipeline([
        ("features", FeatureEngineer()),
        ("preprocess", preprocess),
        ("model", estimator)
    ])

def candidates(seed=21):
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced", random_state=seed, n_jobs=-1)
        ),
        "extra_trees": build_pipeline(
            ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                 class_weight="balanced", random_state=seed, n_jobs=-1)
        ),
        "hist_gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                           l2_regularization=1.0, random_state=seed)
        )
    }
