"""Run D4 diagnostics only."""
import hashlib
import unittest
from collections import defaultdict
import pandas as pd
import numpy as np
import sklearn
from sklearn.utils.validation import check_array
from scipy.sparse import isspmatrix_csr
from src import D4_preprocessing as p
from src import D4_feature_analysis as f
from src.D1_data_validation import CAR, KEY

save = f.save


def audit(d,t,v):
    checks = []
    def check(name,ok,value):
        checks.append(dict(check=name,passed=bool(ok),evidence=value))
        if not ok:
            save('split_validation',checks)
            raise ValueError(name)
    for name in ['D1_validation_issues','D3_dataset_validation','D3_data_dictionary',
                 'D2_class_distribution','D2_threshold_distribution','D2_split_class_distribution']:
        table = pd.read_csv(f.OUT/(name+'.csv'))
        if name.startswith('D1'):
            check(name,not table.blocking.any(),len(table))
        elif name.endswith('validation'):
            check(name,table.status.eq('Verified').all(),len(table))
        elif name.endswith('dictionary'):
            check(name,list(table.field)==list(d),len(table))
        else:
            for r in table.itertuples():
                part = d if r.split=='all' else d[d.split==r.split]
                check(f'{name} {r.split} {r.threshold_pct} {r.label}',
                      part[f'deal_label_{r.threshold_pct}'].eq(r.label).sum()==r.count,r.count)
    check('row_id',d.row_id.is_unique,len(d))
    for k in ['row_id','group_id']:
        n = len(set(t[k]) & set(v[k]))
        check(k+' overlap',n==0,n)
    check('group reconstruction',d.groupby(KEY,sort=True).ngroup().eq(d.group_id).all(),d.group_id.nunique())
    for s in [t,v]:
        check(s.split.iloc[0],len(s)>0,f'{len(s)} rows / {s.group_id.nunique()} groups')
    parent = p.ROOT.parent
    pred = parent/'price_predictions.csv'
    cars = parent/'Member B/Member B/data/clean/cars_final.csv'
    if pred.exists() and cars.exists():
        c = pd.read_csv(pred).sort_values('row_id').reset_index(drop=True)
        b = pd.read_csv(cars)
        for col in c:
            check('C '+col,d[col].equals(c[col]),len(c))
        check('B attributes and price',d[CAR].equals(b[CAR]) and d.actual_price.eq(b.price).all(),len(b))
    else:
        checks.append(dict(check='External sources',passed='Unavailable',evidence='D3 audit only'))
    check('annual mileage',np.allclose(t.mileage_per_year,t.mileage/t.car_age.clip(lower=1)),len(t))
    for a,b in [('brand','brand_group'),('state','region')]:
        check(a+' maps to '+b,t.groupby(a)[b].nunique().max()==1,t[a].nunique())
    save('split_validation',checks)


def inspect_matrix(x,names):
    p.require(isspmatrix_csr(x) and np.issubdtype(x.dtype,np.number) and
              np.isfinite(x.data).all() and x.shape[1]==len(names)==len(set(names)), 'Bad matrix')
    cols = x.tocsc()
    buckets = defaultdict(list)
    constants = []
    for i,c in enumerate(names):
        values = cols[:,i].toarray().ravel()
        if np.ptp(values)==0:
            constants.append(c)
        buckets[values.tobytes()].append(c)
    return ', '.join(constants), ' | '.join(' = '.join(g) for g in buckets.values() if len(g)>1)


def run():
    d = p.load_classification_dataset()
    f.STATUS = 'provisional' if 'provisional' in d.attrs['source'] else 'formal input'
    t,v = [d[d.split==s].copy() for s in ('train','test')]
    audit(d,t,v)
    corr = f.analyse(d,t,v)
    cv = p.build_cv_strategy(t)
    folds = []
    for a,b in cv.split():
        fold = t.iloc[b]
        for target in p.TARGET:
            folds.append(dict(fold=fold.oof_fold.iloc[0],threshold_pct=int(target[-2:]),
                fit_rows=len(a),validation_rows=len(b),validation_groups=fold.group_id.nunique(),
                group_overlap=len(set(t.iloc[a].group_id)&set(fold.group_id)),
                **fold[target].value_counts().to_dict()))
    save('cv_fold_distribution',folds)
    suite = unittest.defaultTestLoader.discover(str(p.ROOT/'tests'),pattern='test_D4_preprocessing.py')
    result = unittest.TextTestRunner().run(suite)
    p.require(result.wasSuccessful() and result.testsRun>=4,'D4 tests failed')
    shapes,validation,columns,scaling,comparison = [],[],[],[],[]
    signatures = {'order':d.row_id.tolist(),'folds':folds,'statistics':t[p.NUM].describe().to_dict()}
    for key in 'ABC':
        num,cat = p.get_feature_columns(key)
        x,z,_,_,_ = p.split_by_existing_partition(d,key)
        signatures[key] = list(x)
        for scale in (True,False):
            mode = 'scaled' if scale else 'unscaled'
            tag = dict(feature_set=key,mode=mode)
            proc = p.build_preprocessor(num,cat,scale)
            train = proc.fit_transform(x)
            test = proc.transform(z)
            names = p.feature_names(proc,num,cat)
            if scale:
                columns.extend(dict(feature_set=key,index=i,feature=c) for i,c in enumerate(names))
            p.require(train.shape[0]==len(t) and test.shape[0]==len(v),'Sample loss')
            shapes.append(dict(**tag,raw=len(x.columns),one_hot=len(names)-len(num),
                total=len(names),train_shape=str(train.shape),test_shape=str(test.shape)))
            signatures[key+mode] = [names]
            for part,matrix in [('train',train),('test',test)]:
                const,dup = inspect_matrix(matrix,names)
                validation.append(dict(**tag,partition=part,dtype=str(matrix.dtype),finite=True,
                    aligned_names=True,constant_columns=const,identical_columns=dup,
                    status='review' if const or dup else 'pass'))
                signatures[key+mode].append([matrix.shape,hashlib.sha256(
                    matrix.data.tobytes()+matrix.indices.tobytes()+matrix.indptr.tobytes()).hexdigest()])
            accepted = 'csr' if scale else ['csc','csr']
            check_array(train,accept_sparse=accepted,dtype=np.float64 if scale else np.float32)
            comparison.append(dict(**tag,models='KNN / SVM' if scale else 'Decision Tree / Random Forest / Gradient Boosting',
                format=train.format,train_zero_fraction=1-train.nnz/np.prod(train.shape),
                test_zero_fraction=1-test.nnz/np.prod(test.shape),fit_format=accepted[0] if not scale else 'csr',
                validation='array compatibility only'))
            values = train[:,:len(num)].toarray()
            if key=='A' and scale:
                scaled = values
            for i,c in enumerate(num):
                u = values[:,i]
                ok = (abs(u.mean())<1e-10 and abs(u.std()-1)<1e-10) if scale else np.allclose(u,x[c])
                p.require(ok,'Scale validation '+c)
                scaling.append(dict(**tag,feature=c,raw_mean=x[c].mean(),raw_std=x[c].std(ddof=0),
                         output_mean=u.mean(),output_std=u.std(),passed=ok))
    for name,rows in [('preprocessed_shapes',shapes),('preprocessing_validation',validation),
                      ('encoded_feature_names',columns),('scaling_summary',scaling),
                      ('preprocessing_comparison',comparison)]:
        save(name,rows)
    save('data_leakage_check',[dict(check=k,status='Verified',evidence=e) for k,e in [
        ('Feature allowlist','D3 policy matched and forbidden-column rejection tested'),
        ('Partition','No shared IDs or groups'),('CV','Disjoint groups in every fold'),
        ('Fold statistics','Medians, modes, means and category sets checked against fitting rows'),
        ('Unseen categories','Isolated all-zero blocks in six configurations'),
        ('Test protection','Transform and integrity checks only. No model selection or resampling')]]
        +[dict(check='Member C provenance',status='Pending',evidence='See D1 validation issues')])
    return d,t,v,corr,folds,scaled,signatures


if __name__=='__main__':
    first = run()[-1]
    files = {path:path.read_bytes() for path in f.OUT.glob('D4_*.csv') if 'reproducibility' not in path.name}
    d,t,v,corr,folds,scaled,second = run()
    checks = [dict(check=k,identical=first[k]==second[k]) for k in first]
    checks.extend(dict(check=path.name,identical=path.read_bytes()==data) for path,data in files.items())
    save('reproducibility_check',checks)
    p.require(all(r['identical'] for r in checks),'Reproducibility failure')
    f.plots(t,corr,folds,scaled)
    from src.D4_report import report
    report(d,t,v,corr,folds)
    print('D4 complete',f.STATUS,sklearn.__version__)
