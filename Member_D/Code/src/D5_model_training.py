from src.D5_model_config import *
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

def search(k,fs,t,sets,cv,tune=False):
    grid=GRID[k] if tune else {}
    params=[{'classifier__'+p:v for p,v in g.items()} for g in (grid if isinstance(grid,list) else [grid])]
    s=GridSearchCV(pipeline(k,fs),params,cv=cv,scoring=SCORE,refit='f1_macro',
                   return_train_score=True,error_score='raise',n_jobs=JOBS)
    s.fit(t[sets[fs]],t[TARGET])
    results=pd.DataFrame(s.cv_results_)
    if tune:
        results.assign(dataset_status=STATUS,feature_set=fs).to_csv(R/'grid_search'/f'D5_{k}_grid_search.csv',index=False)
    b=results.iloc[s.best_index_]
    row=dict(model=k,feature_set=fs,fit_seconds=b.mean_fit_time,score_seconds=b.mean_score_time)
    for metric in SCORE:
        for split,prefix in [('train','train_'),('test','cv_')]:
            row[prefix+metric]=b['mean_'+split+'_'+metric]
            row[prefix+metric+'_std']=b['std_'+split+'_'+metric]
    row['gap']=row['train_f1_macro']-row['cv_f1_macro']
    for i in range(5):
        row[f'fold_{i+1}']=b[f'split{i}_test_f1_macro']
    if k=='DT':
        tree=s.best_estimator_[-1]
        row.update(depth=tree.get_depth(),leaves=tree.get_n_leaves())
    print(k,fs,len(results),s.best_score_,flush=True)
    return row,s.best_estimator_,{p.split('__')[1]:v for p,v in s.best_params_.items()}

def run():
    t,sets,cv,env,digest=prepare()
    y=t[TARGET]
    base={}
    for fs,keys in [('A',MODELS),('B',KEYS)]:
        for k in keys:
            base[k,fs]=search(k,fs,t,sets,cv)[0]
        if fs=='A':
            save('baseline_results',[base['Dummy','A']])
            save('default_model_comparison',list(base.values()))
    save('defaults_by_set',list(base.values()))
    selected={'Dummy':'A'}
    features=[]
    for k in KEYS:
        a,b=[base[k,f]['cv_f1_macro'] for f in 'AB']
        selected[k]='B' if b>=a else 'A'
        features.append(dict(model=k,full=a,reduced=b,difference=b-a,selected=selected[k]))
    save('feature_set_comparison',features)
    dump('selected_feature_sets',dict(selected=selected,reason='Higher default macro F1, B on exact ties'))
    rows=[base['Dummy','A']]
    params={'Dummy':dict(strategy='most_frequent')}
    fitted={'Dummy':pipeline('Dummy','A')}
    improvements=[]
    for k in KEYS:
        fs=selected[k]
        row,fitted[k],params[k]=search(k,fs,t,sets,cv,True)
        rows.append(row)
        old=base[k,fs]['cv_f1_macro']
        improvements.append(dict(model=k,feature_set=fs,default=old,tuned=row['cv_f1_macro'],gain=row['cv_f1_macro']-old))
    save('tuning_improvement',improvements)
    dump('best_hyperparameters',params)
    rank=pd.DataFrame(rows[1:]).sort_values(['cv_f1_macro','cv_balanced_accuracy','cv_f1_macro_std','fit_seconds'],
        ascending=[False,False,True,True])
    rank['rank']=range(1,6)
    win=rank.iloc[0].model
    save('model_comparison',pd.concat([rank,pd.DataFrame(rows[:1])],ignore_index=True))
    save('generalization_analysis',rank[['model','train_accuracy','cv_accuracy','train_f1_macro','cv_f1_macro','cv_f1_macro_std','gap']])
    oof=t[['row_id','group_id','oof_fold',TARGET]].rename(columns={'oof_fold':'cv_fold',TARGET:'actual_deal_label'})
    pooled,classes,matrices=[],[],[]
    meta={}
    for k,model in fitted.items():
        fs=selected[k]
        X=t[sets[fs]]
        row=next(r for r in rows if r['model']==k)
        pred=cross_val_predict(model,X,y,cv=cv,n_jobs=JOBS)
        for i,(_,b) in enumerate(cv,1):
            require(np.isclose(f1_score(y.iloc[b],pred[b],average='macro'),row[f'fold_{i}']),'OOF mismatch')
        oof[k.lower()+'_prediction']=pred
        pooled.append(dict(model=k,accuracy=accuracy_score(y,pred),pooled_macro_f1=f1_score(y,pred,average='macro'),
                           mean_fold_macro_f1=row['cv_f1_macro']))
        for label,counts,stats in zip(LABELS,confusion_matrix(y,pred,labels=LABELS),
                zip(*precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0))):
            matrices.append(dict(model=k,reference=label,**dict(zip(LABELS,counts))))
            classes.append(dict(model=k,label=label,precision=stats[0],recall=stats[1],f1=stats[2],support=int(stats[3])))
        model.fit(X,y)
        num,cat=get_feature_columns(fs)
        for stem in [FILES[k]]+(['best_classifier'] if k==win else []):
            path=M/f'D5_{stem}.joblib'
            joblib.dump(model,path,compress=3)
            require(np.array_equal(model.predict(X),joblib.load(path).predict(X)),'Reload mismatch')
            meta[path.name]=dict(model_name=k,dataset_status=STATUS,dataset_hash=digest,training_sample_count=len(t),
                target_column=TARGET,label_threshold=.15,class_names=LABELS,input_features=sets[fs],
                numerical_features=num,categorical_features=cat,preprocessing_type='scaled' if k in ('KNN','SVM') else 'unscaled',
                best_hyperparameters=params[k],cross_validation_strategy='D4 grouped PredefinedSplit 1-5',
                random_state=42,software_versions=env,model_file_size=path.stat().st_size,reload_verified=True,
                **{p:row[p] for p in ['cv_accuracy','cv_f1_macro','cv_f1_macro_std']})
            meta[path.name].update(cv_macro_f1=row['cv_f1_macro'],cv_macro_f1_std=row['cv_f1_macro_std'])
    dump('model_metadata',dict(best=win,models=meta),M)
    save('classification_oof_predictions',oof)
    save('oof_model_comparison',pooled)
    save('oof_classification_report',classes)
    save('oof_confusion_matrices',matrices)
    ab=[]
    for fs in 'BC':
        p=pipeline(win,fs)
        p.set_params(classifier=fitted[win][-1])
        from sklearn.model_selection import cross_validate
        scores=cross_validate(p,t[sets[fs]],y,cv=cv,scoring=SCORE,error_score='raise')
        ab.append(dict(model=win,feature_set=fs,actual_price=fs=='B',accuracy=scores['test_accuracy'].mean(),
                       macro_f1=scores['test_f1_macro'].mean(),std=scores['test_f1_macro'].std()))
    save('actual_price_ablation',ab)

