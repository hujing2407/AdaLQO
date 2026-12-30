import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import make_scorer, f1_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


def train_svm_classifier(X, y, cv=5, random_state=42, n_jobs=-1):
    """
    X: 训练特征，DataFrame 或二维数组
    y: 二分类标签，0 / 1

    返回:
        model: 用全部训练数据重新拟合的最佳 Pipeline
        search: GridSearchCV 对象，包含参数和交叉验证结果
    """
    y = np.asarray(y).ravel()

    labels, counts = np.unique(y, return_counts=True)
    if set(labels) != {0, 1}:
        raise ValueError("y 必须包含 0 和 1 两类。")

    if cv < 2:
        raise ValueError("cv 必须至少为 2。")

    # 保证每折都有少数类，并为 SMOTE 留出足够样本
    minority_count = int(counts.min())
    n_splits = min(cv, minority_count)

    if n_splits < 2:
        raise ValueError("少数类样本不足，无法进行交叉验证。")

    min_train_minority = (
        minority_count - int(np.ceil(minority_count / n_splits))
    )

    if min_train_minority < 2:
        raise ValueError("每折训练中的少数类至少需要 2 个样本才能使用 SMOTE。")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(
            random_state=random_state,
            k_neighbors=min(5, min_train_minority - 1)
        )),
        ("svm", SVC()),
    ])

    param_grid = [
        # {
        #     "svm__kernel": ["linear"],
        #     "svm__C": [0.01, 0.1, 1, 10, 100],
        # },
        {
            "svm__kernel": ["rbf"],
            "svm__C": [0.1, 1, 10, 100],
            "svm__gamma": ["scale", 0.001, 0.01, 0.1, 1],
        },
    ]

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=make_scorer(f1_score, pos_label=1, zero_division=0),
        cv=StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        ),
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
    )

    search.fit(X, y)

    print("Best parameters:", search.best_params_)
    print(f"Best CV F1-score (class 1): {search.best_score_:.4f}")

    return search.best_estimator_, search