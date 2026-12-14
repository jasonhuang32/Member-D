"""D4 preprocessing factories. No fitted objects are shared between calls."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM = 'year car_age engine_size mileage mileage_per_year actual_price'.split()
CAT = 'brand model gear_type state brand_group region body_type'.split()
META = 'row_id split oof_fold group_id'.split()
TARGET = [f'deal_label_{k}' for k in (10, 15, 20)]
AUDIT = ['predicted_price', 'price_deviation']
LABELS = ['Underpriced', 'Fair', 'Overpriced']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_features(columns):
    cols = list(columns)
    bad = set(cols) - set(NUM + CAT)
    require(not bad and len(cols) == len(set(cols)), f'Forbidden or duplicate columns {bad}')


def get_feature_columns(feature_set):
    require(feature_set in ('A', 'B', 'C'), 'Choose A, B or C')
    numerical = dict(A=NUM, B=NUM[1:], C=NUM[1:-1])
    return numerical[feature_set].copy(), CAT.copy()


def load_classification_dataset(data_path=None):
    path = Path(data_path) if data_path else ROOT / 'data'
    if path.is_dir():
        base = path / 'deal_classification_dataset.csv'
        path = base if base.exists() else path / 'deal_classification_dataset_provisional.csv'
    d = pd.read_csv(path)
    d.attrs['source'] = path.name
    require(set(d) == set(NUM + CAT + META + AUDIT + TARGET), 'Review changed schema')
    require(d.row_id.is_unique and not d[META].isna().any().any(), 'Missing metadata or duplicate ID')
    require(set(d.split) == {'train','test'} and d.groupby('group_id').split.nunique().max() == 1,
            'Invalid partition or group overlap')
    require(d.row_id.tolist() == list(range(len(d))), 'Check zero-based row alignment')
    require(d.loc[d.split == 'test','oof_fold'].eq(0).all(), 'Wrong test marker')
    t = d[d.split == 'train']
    require((t.year + t.car_age).eq(2024).all(), 'Revisit B and C before dropping year')
    return d


def split_by_existing_partition(df, feature_set, threshold=15):
    target = f'deal_label_{threshold}'
    require(target in TARGET, 'Unsupported threshold')
    num, cat = get_feature_columns(feature_set)
    validate_features(num + cat)
    tr, te = [df[df.split == part].copy() for part in ('train','test')]
    return tr[num+cat], te[num+cat], tr[target], te[target], tr.group_id


def build_preprocessor(numerical_features, categorical_features, scale_numeric=True):
    num, cat = list(numerical_features), list(categorical_features)
    validate_features(num + cat)
    require(set(num) <= set(NUM) and set(cat) <= set(CAT), 'Wrong feature type')
    steps = [('impute', SimpleImputer(strategy='median'))]
    if scale_numeric:
        steps.append(('scale', StandardScaler()))
    enc = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                    ('encode', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', Pipeline(steps), num), ('cat', enc, cat)],
                             remainder='drop', sparse_threshold=1.0)


def build_cv_strategy(train_data):
    t = train_data
    require(t.split.eq('train').all() and t.oof_fold.gt(0).all(), 'Use only marked training rows')
    require(t.groupby('group_id').oof_fold.nunique().max() == 1, 'Group crosses folds')
    require(t.oof_fold.nunique() == 5, 'Review changed fold design')
    cv = PredefinedSplit(t.oof_fold.to_numpy(dtype=int))
    for a, b in cv.split():
        require(not set(t.group_id.iloc[a]).intersection(t.group_id.iloc[b]), 'Group overlap')
        for label in TARGET:
            for idx in (a,b):
                require(set(t[label].iloc[idx]) == set(LABELS), 'Missing class')
    return cv


def feature_names(p, num, cat):
    enc = p.named_transformers_['cat']['encode']
    method = getattr(enc, 'get_feature_names_out', None) or enc.get_feature_names
    return list(num) + list(method(cat))

