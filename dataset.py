from pathlib import Path

import pandas as pd

from models import DatasetRowChurn
from preprocess import prepare_data, split_info, split_train_test

DATA_PATH = Path(__file__).resolve().parent / "data" / "churn_dataset.csv"


class ChurnDataset:
    def __init__(self, path: Path | str = DATA_PATH, test_size: float = 0.2, random_state: int = 42) -> None:
        self.path = Path(path)
        self.test_size = test_size
        self.random_state = random_state
        self.df: pd.DataFrame = pd.read_csv(self.path)

        self.X, self.y = prepare_data(self.df)
        self.X_train, self.X_test, self.y_train, self.y_test = split_train_test(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

    def to_rows(self) -> list[DatasetRowChurn]:
        return [DatasetRowChurn(**row) for row in self.df.to_dict(orient="records")]

    def preview(self, n: int = 5) -> list[dict]:
        return self.df.head(n).to_dict(orient="records")

    def info(self) -> dict:
        churn_counts = {int(k): int(v) for k, v in self.df["churn"].value_counts().sort_index().items()}
        return {
            "rows": int(self.df.shape[0]),
            "columns": int(self.df.shape[1]),
            "feature_names": list(self.df.columns),
            "churn_distribution": churn_counts,
        }

    def get_split_info(self) -> dict:
        return split_info(self.y_train, self.y_test, test_size=self.test_size)
