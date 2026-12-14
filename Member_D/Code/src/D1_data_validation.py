from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
KEY = "brand model year mileage engine_size gear_type state".split()
CAR = "brand model year car_age engine_size mileage gear_type state mileage_per_year brand_group region body_type".split()


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def profile(path, df):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for col, x in df.items():
        rec = dict(file=path.name, rows=len(df), columns=len(df.columns), field=col,
                   dtype=str(x.dtype), missing=x.isna().sum(), unique=x.nunique(),
                   duplicate_rows=df.duplicated().sum(), sha256=digest)
        if pd.api.types.is_numeric_dtype(x):
            y = x[np.isfinite(x)]
            rec.update(y.describe().to_dict())
            rec.update(nonfinite=(~np.isfinite(x)).sum(), zero=(x == 0).sum(), negative=(x < 0).sum())
            if col not in ['row_id', 'oof_fold', 'group_id']:
                a, b = y.quantile([.25, .75])
                flags = y[~y.between(a-1.5*(b-a), b+1.5*(b-a))]
                rec.update(iqr_flags=len(flags), flagged_positions=' '.join(map(str, flags.index)))
        yield rec


def run():
    for folder in (OUT, FIG, ROOT / 'data'):
        folder.mkdir(exist_ok=True)
    paths = [next(BASE.rglob(name)) for name in ('cars_final.csv', 'cars_features.csv', 'price_predictions.csv')]
    f, raw, p = frames = [pd.read_csv(x, float_precision='round_trip') for x in paths]
    summary = pd.DataFrame([r for path, df in zip(paths, frames) for r in profile(path, df)])
    save(summary, 'D1_dataset_summary')
    issues, checks = [], []

    def check(name, ok, detail, split=False, critical=True):
        status = 'Verified' if ok else 'Failed'
        row = dict(check=name, status=status, evidence=str(detail), blocking=critical and not ok)
        issues.append(row)
        if split:
            checks.append(row)

    def flush():
        save(pd.DataFrame(issues), 'D1_validation_issues')
        if checks:
            save(pd.DataFrame(checks), 'D1_split_validation')
        if any(r['blocking'] for r in issues):
            raise ValueError([r['check'] for r in issues if r['blocking']])

    n = len(f)
    check('Equal lengths', n == len(raw) == len(p), [len(x) for x in frames])
    check('Unique continuous integer IDs', p.row_id.dtype.kind in 'iu' and
          sorted(p.row_id) == list(range(n)), p.row_id.nunique())
    check('Original prediction order', p.row_id.tolist() == list(range(n)), 'Join by ID regardless', critical=False)
    for path, df in zip(paths, frames):
        miss = df.isna().sum()
        check(path.name+' completeness', not miss.any(), miss[miss > 0].to_dict(), critical=df is not raw)
        check(path.name+' full row uniqueness', not df.duplicated().any(),
              f'Repeated positions including first occurrences: {df.index[df.duplicated(keep=False)].tolist()}', critical=False)
        for c in df.select_dtypes('number'):
            x = df[c]
            positive = c in ['price','actual_price','predicted_price','engine_litre','engine_size','year']
            valid = np.isfinite(x) & ((x > 0) if positive else (x >= 0))
            check(path.name+' valid '+c, valid.all(), f'{(~valid).sum()} invalid')
    flush()
    p = p.sort_values('row_id').reset_index(drop=True)
    aliases = {'engine_litre':'engine_size','gear':'gear_type'}
    g = raw.rename(columns=aliases)
    comparison = []
    for c in f:
        bad = f[c].ne(g[c]) & ~(f[c].isna() & g[c].isna())
        idx = f.index[bad]
        examples = ' | '.join(f'{i}: {g.at[i,c]} -> {f.at[i,c]}' for i in idx[:3])
        comparison.append(dict(features_field=next((k for k,v in aliases.items() if v == c), c),
                               final_field=c, matched=n-len(idx), differences=len(idx),
                               examples_features_to_final=examples))
        check('B versions agree on '+c, not len(idx), f'{len(idx)} differences. {examples}', critical=False)
    save(pd.DataFrame(comparison), 'D1_feature_comparison')
    for df, year, name in [(f,2024,'final'),(g,2026,'features')]:
        for field, expected in [('car_age',year-df.year),('mileage_per_year',df.mileage/df.car_age.clip(lower=1)),
                                ('log_price',np.log1p(df.price))]:
            bad = ~np.isclose(df[field],expected,rtol=1e-12,atol=1e-12)
            check(name+' derivation '+field, not bad.any(), f'{bad.sum()} mismatches', critical=False)
    a = pd.read_csv(BASE/'resale_car_clean.csv',float_precision='round_trip')
    check('A to B shared fields', f[list(a)].eq(a).all().all(), str(a.ne(f[list(a)]).sum().to_dict()) + ' | ' + str(a.brand.compare(f.brand).value_counts().to_dict()),critical=False)
    check('Price agreement by row_id', f.price.eq(p.actual_price).all(), f'{(f.price!=p.actual_price).sum()} differences')
    reconstructed = f.groupby(KEY,sort=True).ngroup()
    check('Seven-field group reconstruction', reconstructed.eq(p.group_id).all(),
          f'{reconstructed.eq(p.group_id).sum()} IDs match', True)
    train, test = p.split.eq('train'), p.split.eq('test')
    check('Split values', set(p.split)=={'train','test'}, p.split.value_counts().to_dict(), True)
    for tag, sel in [('train',train),('test',test)]:
        check(tag+' size', sel.any(), f'{sel.sum()} ({sel.mean():.2%})',True)
    for c in ['row_id','group_id']:
        overlap = set(p.loc[train,c]) & set(p.loc[test,c])
        check(c+' overlap', not overlap, len(overlap),True)
    counts = p.loc[train,'oof_fold'].value_counts().sort_index()
    check('Positive training folds', (counts.index>0).all() and len(counts)>1, counts.to_dict(),True)
    check('Fold size range at most one', counts.max()-counts.min()<=1, counts.max()-counts.min(),True,False)
    check('Separate test marker', p.loc[test,'oof_fold'].eq(0).all(), p.loc[test,'oof_fold'].unique(),True)
    for name, key in [('group_id',p.group_id),('12 attributes',f.groupby(CAR).ngroup())]:
        for col, mask in [('split',train|test),('oof_fold',train)]:
            cross = (p.loc[mask].groupby(key)[col].nunique()>1).sum()
            check(name+' crossing '+col, cross==0, cross,True)
    with zipfile.ZipFile(BASE/'Member_E.zip') as z:
        schema = json.loads(z.read('Member_E/models/schema.json'))
        t = pd.read_csv(z.open('Member_E/results/test_errors.csv'),float_precision='round_trip').set_index('row_id').sort_index()
    check('Exported inference schema', schema['input_columns']==CAR and schema['reference_year']==2024,
          schema['input_columns'],critical=False)
    check('Test ID coverage', t.index.equals(p.index[test]), len(t),True)
    for c in ['brand','model','year','state','actual_price','predicted_price','group_id','split','oof_fold']:
        values = (f if c in f else p).loc[test,c]
        check('Test export '+c, values.equals(t[c]) or values.eq(t[c]).all(), int(values.ne(t[c]).sum()),True)
    pending = ['Exact training file, hash, original index and group construction',
               'Training predictions produced strictly out of fold with grouped fitting',
               'Test data excluded from fitting, tuning and selection',
               'Preprocessing fitted inside each training fold and refitted only on train',
               'Price, log_price and all target proxies excluded throughout regression']
    for item in pending:
        issues.append(dict(check=item,status='Requires Confirmation',evidence='Request Member C training code or run logs',blocking=False))
    flush()
    lines = ['# D1 | Data validation', '', 'HUANG BOWEN · AIT2509019', '',
             '## Source audit', '']
    for path, df in zip(paths, frames):
        lines.append(f'- {path.name} — {df.shape[0]} rows × {df.shape[1]} fields, {df.isna().sum().sum()} missing cells, {df.duplicated().sum()} repeated rows beyond the first.')
    lines += ['', 'D1_dataset_summary.csv gives SHA-256 hashes, field types, descriptive statistics and zero-based positions outside 1.5 IQR fences. Identifiers and fold markers are excluded from outlier screening. Flags indicate values for review. All records are retained.']
    for r in summary[summary.field.isin(['price','actual_price','predicted_price'])].to_dict('records'):
        lines.append(f"- {r['file']} / {r['field']} — RM {r['min']:,.2f} to {r['max']:,.2f}, {int(r['iqr_flags'])} IQR flags. Check high-value listings against their source before considering exclusions.")
    lines += ['', '## Vehicle correspondence', '',
              f"Member C’s handoff README identifies zero-based positions in B’s original file. Join on row_id only. {p.actual_price.duplicated(False).sum()} records share an asking price with another listing. Sorted dense group numbers on {', '.join(KEY)} reproduce {reconstructed.eq(p.group_id).sum()} of {n} IDs across {p.group_id.nunique()} groups.",
              f"The test export supplies independent fields for {len(t)} test IDs. The schema specifies reference year {schema['reference_year']} and the 12 vehicle inputs. These checks support positional alignment but cannot distinguish swaps within identical groups and prices or prove training provenance.",
              '', '## Feature versions', '',
              'Use cars_final.csv as specified in the group brief. Compare engine_litre with engine_size and gear with gear_type. Description and location occur only in cars_features. Compare year plus age against 2026 in features and 2024 in final. Check annual mileage as mileage divided by age floored at one and log price as log1p(price).',
              'Ask B to confirm the intended model names and age convention. Retain final values without imputation or rewriting. Repeated feature rows are retained to preserve C’s partition. Ask B to check whether these are separate listings. Missing alternate model positions are ' + str(g.index[g.model.isna()].tolist()) + '.']
    for r in comparison:
        if r['differences']:
            lines.append(f"- {r['final_field']} — {r['differences']} differences. Examples by ID from features to final (nan means missing) — {r['examples_features_to_final']}")
    lines += ['', '## Split and leakage evidence', '', 'Verified refers to the stated artifact check only. Failed comparisons are recorded even when limited to the alternate file. The inference schema cannot certify fitting history.', '']
    lines += [f"- **{r['status']}** · {r['check']} — {r['evidence']}" for r in issues if r in checks or r['status']!='Verified' or 'schema' in r['check'] or 'derivation' in r['check'] or 'A to B' in r['check']]
    (OUT/'D1_data_validation_report.md').write_text('\n'.join(lines),encoding='utf8')
    return f,p


if __name__ == '__main__':
    run()

