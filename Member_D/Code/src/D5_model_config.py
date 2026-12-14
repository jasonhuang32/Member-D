import numpy as np
import pandas as pd
import joblib, sklearn, matplotlib, scipy, os, platform, json, hashlib
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from src.D4_preprocessing import (ROOT, LABELS, require, validate_features,
    get_feature_columns, build_preprocessor, build_cv_strategy, load_classification_dataset)

R, M, F = [ROOT / n for n in ('results','models','figures')]
STATUS = 'Provisional'
TARGET = 'deal_label_15'
SEED = 42
JOBS = min(8, joblib.cpu_count())
MODELS = dict(Dummy=DummyClassifier(strategy='most_frequent',random_state=42),
              KNN=KNeighborsClassifier(algorithm='kd_tree'), DT=DecisionTreeClassifier(random_state=42),
              RF=RandomForestClassifier(random_state=42,n_jobs=1),
              GB=GradientBoostingClassifier(random_state=42), SVM=SVC(random_state=42))
KEYS = list(MODELS)[1:]
FILES = dict(zip(MODELS,'dummy_baseline knn decision_tree random_forest gradient_boosting svm'.split()))
W = [None,'balanced']
C = [0.1,1,10,100]
GRID = dict(
    KNN=dict(n_neighbors=[3,5,7,11,15,21],weights=['uniform','distance'],p=[1,2]),
    DT=dict(criterion=['gini','entropy'],max_depth=[3,5,10,None],min_samples_leaf=[1,3,5],class_weight=W),
    RF=dict(n_estimators=[100,200],max_depth=[5,10,None],min_samples_leaf=[1,3],
            max_features=['sqrt',0.5],class_weight=W),
    GB=dict(n_estimators=[50,100,200],learning_rate=[0.05,0.1,0.2],max_depth=[1,2,3],subsample=[0.8,1.0]),
    SVM=[dict(kernel=['linear'],C=C,class_weight=W),
         dict(kernel=['rbf'],C=C,gamma=['scale',0.01,0.1,1],class_weight=W)])
SCORE = dict(accuracy='accuracy',balanced_accuracy='balanced_accuracy')
for name,func in [('precision_macro',precision_score),('recall_macro',recall_score),
                  ('f1_macro',f1_score),('f1_weighted',f1_score)]:
    SCORE[name] = make_scorer(func,average=name.split('_')[1],labels=LABELS,zero_division=0)
for label in LABELS:
    SCORE[label] = make_scorer(recall_score,labels=[label],average='macro',zero_division=0)

def dump(name,data,folder=R):
    (folder/f'D5_{name}.json').write_text(json.dumps(dict(dataset_status=STATUS,**data),
        indent=2,default=str),encoding='utf8')

def save(name,rows):
    frame = pd.DataFrame(rows).copy()
    frame['dataset_status'] = STATUS
    frame.to_csv(R/f'D5_{name}.csv',index=False)
    return frame

def pipeline(key,fs):
    from sklearn.base import clone
    prep = build_preprocessor(*get_feature_columns(fs),scale_numeric=key in ('KNN','SVM'))
    if key=='KNN':
        prep.set_params(sparse_threshold=0.0)
    return Pipeline([('preprocessor',prep),('classifier',clone(MODELS[key]))])

def prepare():
    M.mkdir(exist_ok=True)
    (R/'grid_search').mkdir(exist_ok=True)
    d = load_classification_dataset()
    path = ROOT/'data'/d.attrs['source']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest=='8ddb650c404ed40ed3e7a136ae3d3a7cfc02b0710b813a3f842a2b45c8db8dcc',
            'Changed input. Recheck D1-D4 and update approved hash and status.')
    require(not pd.read_csv(R/'D1_validation_issues.csv').blocking.any(),'Blocked D1')
    require(pd.read_csv(R/'D3_dataset_validation.csv').status.eq('Verified').all(),'D3')
    v=pd.read_csv(R/'D4_preprocessing_validation.csv')
    require(len(v)==12 and v.finite.all() and v.aligned_names.all(),'D4')
    spec=json.loads((R/'D4_feature_sets.json').read_text(encoding='utf-8-sig'))
    sets=spec['feature_sets']
    require(spec['default_target']==TARGET and spec['status'].lower()==STATUS.lower(),'D4 status')
    for fs,cols in sets.items():
        validate_features(cols)
        require(cols==sum(get_feature_columns(fs),[]),'Feature policy mismatch')
    t=d.loc[d.split=='train'].reset_index(drop=True)
    require((len(d),len(t))==(968,774),'Partition')
    dev=(t.actual_price-t.predicted_price)/t.predicted_price
    require(np.allclose(dev,t.price_deviation) and np.array_equal(t[TARGET],
        np.select([dev<-.15,dev>.15],[LABELS[0],LABELS[2]],default=LABELS[1])),'Label drift')
    cv=list(build_cv_strategy(t).split())
    checks=[]
    for i,(a,b) in enumerate(cv,1):
        require(len(a)>=21 and t.oof_fold.iloc[b].eq(i).all(),'Fold error')
        checks.append(dict(fold=i,fit=len(a),validation=len(b),groups=t.group_id.iloc[b].nunique(),
            overlap=len(set(t.group_id.iloc[a])&set(t.group_id.iloc[b])),**t[TARGET].iloc[b].value_counts().to_dict()))
    save('cv_validation',checks)
    save('cv_fold_assignments',t[['row_id','group_id','oof_fold']].rename(columns={'oof_fold':'cv_fold'}))
    env={m.__name__:m.__version__ for m in (np,pd,sklearn,joblib,matplotlib,scipy)}
    env.update(python=platform.python_version(),OS=platform.platform(),cpu=os.cpu_count(),available=joblib.cpu_count())
    try:
        import psutil
        env['available_RAM_bytes']=psutil.virtual_memory().available
    except ImportError:
        pass
    dump('environment',env)
    dump('experiment_config',dict(source=path.name,sha256=digest,random_state=42,n_jobs=JOBS,
         feature_sets=sets,target=TARGET,grids=GRID,metrics=list(SCORE),defaults={k:m.get_params() for k,m in MODELS.items()},
         rule='Higher mean fold macro F1. Exact feature ties prefer B. Rank ties by balanced accuracy then lower SD then fit time. Grid ties use first candidate.'))
    return t,sets,cv,env,digest

