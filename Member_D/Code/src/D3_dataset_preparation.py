import csv
from decimal import Decimal
import numpy as np
import pandas as pd
from D1_data_validation import ROOT, BASE, OUT, CAR, save
from D2_label_generation import THRESHOLDS, distribution

FIELDS = ['row_id'] + CAR + 'actual_price predicted_price split oof_fold group_id price_deviation deal_label_10 deal_label_15 deal_label_20'.split()
DESCRIPTIONS = [
    'Zero-based original position', 'Manufacturer', 'Model name as supplied',
    'Manufacturing year', 'Age in years at 2024', 'Engine displacement in litres',
    'Odometer in km', 'Transmission', 'Listing state', 'Mean km per year',
    'Brand category', 'Malaysian region', 'Vehicle body style', 'Asking price in MYR',
    'Regression estimate in MYR', 'Original train or test assignment',
    'Training fold number or zero for test', 'Vehicle group identifier',
    'Relative deviation as a fraction', 'Class at ±10%', 'Class at ±15%', 'Class at ±20%']


def document(df):
    dictionary, usage = [], []
    for c, desc in zip(FIELDS, DESCRIPTIONS):
        source = 'cars_final.csv' if c in CAR else 'D2' if c.startswith('deal_') or c=='price_deviation' else 'price_predictions.csv'
        dictionary.append(dict(field=c,description=desc,dtype=str(df[c].dtype),source=source))
        if c in CAR or c=='actual_price':
            role = 'Candidate'
            reason = 'Asking price available at inference' if c=='actual_price' else 'Vehicle attribute available at inference'
        elif c.startswith('deal_'):
            role = 'Default target' if c=='deal_label_15' else 'Alternative target'
            reason = 'Outcome or closely related target'
        elif c in ['predicted_price','price_deviation']:
            role,reason = 'Audit only','Direct ingredient of label rule'
        else:
            role,reason = 'Tracking only','Identifier or partition metadata'
        usage.append(dict(field=c,role=role,input_policy='Candidate' if role=='Candidate' else 'Excluded',reason=reason))
    save(pd.DataFrame(dictionary),'D3_data_dictionary')
    save(pd.DataFrame(usage),'D3_feature_usage')


def run(f,p,d,stats):
    cars = f[CAR].copy()
    cars.insert(0,'row_id',f.index)
    merged = cars.merge(d,on='row_id',validate='one_to_one',how='outer',indicator=True,sort=False)
    if not merged['_merge'].eq('both').all():
        raise ValueError('Unmatched IDs')
    file = ROOT/'data'/'deal_classification_dataset_provisional.csv'
    tmp = file.with_suffix('.tmp')
    merged[FIELDS].to_csv(tmp,index=False)
    df = pd.read_csv(tmp,float_precision='round_trip')
    with tmp.open(encoding='utf8') as fh:
        header = next(csv.reader(fh))
    checks = []

    def verify(test,ok,evidence):
        checks.append(dict(check=test,status='Verified' if ok else 'Failed',evidence=str(evidence)))

    verify('Pandas round trip',df.equals(merged[FIELDS].reset_index(drop=True)),df.shape)
    verify('Exact unique schema without index, price or log_price',header==FIELDS and len(set(header))==len(header),len(header))
    verify('Source coverage',len(df)==len(f)==len(p),len(df))
    verify('Unique IDs in original order',df.row_id.is_unique and df.row_id.tolist()==list(f.index),df.row_id.nunique())
    verify('Missing cells',not df.isna().any().any(),df.isna().sum().sum())
    verify('Vehicle fields unchanged',df[CAR].equals(f[CAR]),len(CAR))
    for c in p:
        verify(c+' unchanged',df[c].equals(p[c]),df[c].ne(p[c]).sum())
    verify('Original B price',df.actual_price.eq(f.price).all(),df.actual_price.ne(f.price).sum())
    formula = (df.actual_price-df.predicted_price)/df.predicted_price
    verify('Deviation precision',np.allclose(formula,df.price_deviation,rtol=0,atol=1e-14),abs(formula-df.price_deviation).max())
    raw = pd.read_csv(BASE/'price_predictions.csv',dtype={'actual_price':str,'predicted_price':str}).sort_values('row_id')
    for k in THRESHOLDS:
        expected = []
        for a,b in zip(raw.actual_price,raw.predicted_price):
            x,y = Decimal(a)*100,Decimal(b)
            expected.append('Underpriced' if x < y*(100-k) else 'Overpriced' if x > y*(100+k) else 'Fair')
        errors = df[f'deal_label_{k}'].ne(expected).sum()
        verify(f'Price bounds at {k}%',errors==0,errors)
    verify('D2 counts and percentages by split and threshold',distribution(df).equals(stats),len(stats))
    save(pd.DataFrame(checks),'D3_dataset_validation')
    if any(r['status']=='Failed' for r in checks):
        raise ValueError(checks)
    tmp.replace(file)
    document(df)
    report = f"""# D3 | Classification dataset preparation

**Provisional** · {file.name} · {len(df)} listings × {len(df.columns)} fields

The outer one-to-one join on zero-based row_id required every source row on both sides. All {len(checks)} export checks passed after pandas reloaded the file. Error counts for unchanged fields and price bounds are zero. Bounds were independently verified by multiplying the original decimal prices by integer percentages.

## Input policy

Use the 12 unchanged vehicle attributes from cars_final and the observed asking price as candidates. Retain actual_price once. Omit price and log_price. The default target is deal_label_15. Use deal_label_10 and deal_label_20 only as alternative outcomes. Exclude all targets, predicted price, deviation, identifiers, split and fold from inputs. D3_feature_usage.csv defines the allowlist. Learning the rule from the prediction itself would give misleading results.

## Release conditions

The original split and all repeated records remain intact. The output supports exploratory preparation only. Ask B about duplicate listings, shortened model names and the reference year. Obtain C’s source file hash, index and group logic, fold assignments and fitting code. Check that each training prediction excluded its group, preprocessing used only the fitting partition, test data stayed outside model selection and price-derived features were absent. Revalidate after any source change before designating a final dataset.

No feature selection, encoding, scaling, resampling or model fitting was performed.
"""
    (OUT/'D3_dataset_preparation_report.md').write_text(report,encoding='utf8')
    return file


if __name__ == '__main__':
    import D1_data_validation as d1
    import D2_label_generation as d2
    f,p = d1.run()
    run(f,p,*d2.run(p))
