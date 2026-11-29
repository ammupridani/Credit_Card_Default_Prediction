import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CreditCardFeatureEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, feature_columns):
        self.feature_columns = feature_columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        encoded_data = pd.DataFrame(index=X.index)

        for column in self.feature_columns:

            if column.startswith(("SEX_", "EDUCATION_", "MARRIAGE_")):

                category, value = column.split("_", 1)

                if category not in X.columns:
                    raise ValueError(
                        f"Missing input column: {category}"
                    )

                try:
                    encoded_data[column] = (
                        pd.to_numeric(X[category], errors="coerce")
                        == float(value)
                    ).astype(int)

                except ValueError:
                    encoded_data[column] = (
                        X[category].astype(str) == value
                    ).astype(int)

            else:
                if column not in X.columns:
                    raise ValueError(
                        f"Missing input column: {column}"
                    )

                encoded_data[column] = X[column]

        return encoded_data[self.feature_columns]