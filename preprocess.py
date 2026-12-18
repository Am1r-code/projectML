"""Preprocessing from our Week 2 notebook, packaged as one scikit-learn transformer.

It takes RAW house details (the columns in RAW_COLUMNS) and returns the 52 processed
features that the Week 3 models were trained on. Every statistic (medians, encoder,
scaler) is learned from the training data only, exactly as in Week 2.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_COLUMNS = ["Type", "Method", "Regionname", "CouncilArea", "Rooms", "Bedroom2",
               "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt", "Distance",
               "Propertycount", "Lattitude", "Longtitude", "SaleYear", "SaleMonth"]
CAT_FEATURES = ["Type", "Method", "Regionname", "CouncilArea"]
SCALE_COLS = ["Rooms", "Bedroom2", "Bathroom", "Car", "Distance", "Propertycount",
              "Lattitude", "Longtitude", "SaleYear", "SaleMonth", "LogLandsize",
              "Rooms_x_Distance", "HouseAge", "LogBuildingArea"]


class MelbPreprocessor(BaseEstimator, TransformerMixin):
    def _clean(self, X):
        X = X[RAW_COLUMNS].copy()
        for c in RAW_COLUMNS:
            if c not in CAT_FEATURES:
                X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        # impossible values become missing (Week 2, section 4)
        X.loc[(X["YearBuilt"] < 1800) | (X["YearBuilt"] > X["SaleYear"]), "YearBuilt"] = np.nan
        X.loc[(X["BuildingArea"] < 10) | (X["BuildingArea"] > 3000), "BuildingArea"] = np.nan
        X.loc[X["Bathroom"] == 0, "Bathroom"] = np.nan
        # missing-value indicators, created before imputation
        X["BuildingArea_missing"] = X["BuildingArea"].isnull().astype(int)
        X["YearBuilt_missing"] = X["YearBuilt"].isnull().astype(int)
        X["LogLandsize"] = np.log1p(X["Landsize"])
        X["Rooms_x_Distance"] = X["Rooms"] * X["Distance"]
        return X

    def _impute_and_build(self, X):
        for col in ["BuildingArea", "YearBuilt"]:
            by_type = X["Type"].map(self.type_medians_[col])
            X[col] = X[col].fillna(by_type).fillna(self.overall_medians_[col])
        for col in ["Car", "Bathroom"]:
            X[col] = X[col].fillna(self.count_medians_[col])
        X["CouncilArea"] = X["CouncilArea"].fillna("Unknown")
        X["HouseAge"] = X["SaleYear"] - X["YearBuilt"]
        X["LogBuildingArea"] = np.log1p(X["BuildingArea"])
        return X.drop(columns=["Landsize", "BuildingArea", "YearBuilt"])

    def fit(self, X, y=None):
        X = self._clean(X)
        self.type_medians_ = {c: X.groupby("Type")[c].median().to_dict()
                              for c in ["BuildingArea", "YearBuilt"]}
        self.overall_medians_ = {c: float(X[c].median()) for c in ["BuildingArea", "YearBuilt"]}
        self.count_medians_ = {c: float(X[c].median()) for c in ["Car", "Bathroom"]}
        X = self._impute_and_build(X)
        self.encoder_ = OneHotEncoder(drop="first", min_frequency=50,
                                      handle_unknown="infrequent_if_exist",
                                      sparse_output=False)
        enc = self.encoder_.fit_transform(X[CAT_FEATURES])
        self.encoded_cols_ = list(self.encoder_.get_feature_names_out(CAT_FEATURES))
        rest = X.drop(columns=CAT_FEATURES)
        self.scaler_ = StandardScaler().fit(rest[SCALE_COLS])
        self.rest_cols_ = list(rest.columns)
        self.feature_names_out_ = self.rest_cols_ + self.encoded_cols_
        return self

    def transform(self, X):
        X = self._impute_and_build(self._clean(X))
        enc = self.encoder_.transform(X[CAT_FEATURES])
        rest = X.drop(columns=CAT_FEATURES)[self.rest_cols_].copy()
        rest[SCALE_COLS] = self.scaler_.transform(rest[SCALE_COLS])
        out = pd.concat([rest.reset_index(drop=True),
                         pd.DataFrame(enc, columns=self.encoded_cols_)], axis=1)
        return out
