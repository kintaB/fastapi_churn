from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

# Числовые признаки (continuous / counts / binary flag)
NUMERIC_FEATURES: list[str] = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled",
]

# Категориальные признаки (строки)
CATEGORICAL_FEATURES: list[str] = [
    "region",
    "device_type",
    "payment_method",
]

TARGET_COLUMN = "churn"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Отделяет X и y, обрабатывает пропуски, фиксирует типы признаков."""
    data = df.copy()

    for col in NUMERIC_FEATURES:
        if col not in data.columns:
            raise KeyError(f"Missing numeric feature: {col}")
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    for col in CATEGORICAL_FEATURES:
        if col not in data.columns:
            raise KeyError(f"Missing categorical feature: {col}")
        if data[col].isna().any():
            mode = data[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            data[col] = data[col].fillna(fill_value)

    if TARGET_COLUMN not in data.columns:
        raise KeyError(f"Missing target column: {TARGET_COLUMN}")

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(int)
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разбиение на train/test со stratify по churn."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def class_distribution(y: pd.Series) -> dict[int, int]:
    return {int(k): int(v) for k, v in y.value_counts().sort_index().items()}


def split_info(
    y_train: pd.Series,
    y_test: pd.Series,
    test_size: float = 0.2,
) -> dict:
    return {
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "test_size_ratio": test_size,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "churn_distribution_train": class_distribution(y_train),
        "churn_distribution_test": class_distribution(y_test),
    }
