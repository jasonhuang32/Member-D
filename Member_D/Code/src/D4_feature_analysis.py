"""Training diagnostics and plots for D4."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import D4_preprocessing as p

OUT = p.ROOT / 'results'
FIG = p.ROOT / 'figures'
COLORS = ['#16796E','#345A91','#BE5729']


def save(name, rows):
    table = pd.DataFrame(rows).copy()
    table['dataset_status'] = STATUS
    table.to_csv(OUT / f'D4_{name}.csv', index=False, encoding='utf-8-sig')


def analyse(d, t, test):
    policy = pd.read_csv(OUT/'D3_feature_usage.csv').set_index('field')
    p.require(set(policy.query("input_policy=='Candidate'").index) == set(p.NUM+p.CAT), 'D3 policy changed')
    roles = {c: k for k,cols in [('numeric',p.NUM),('nominal',p.CAT),('target',p.TARGET),
                                 ('metadata',p.META),('audit',p.AUDIT)] for c in cols}
    save('feature_selection', [dict(feature_name=c,data_type=str(d[c].dtype),feature_category=roles[c],
         used_as_input=c in p.NUM+p.CAT, used_as_target=c in p.TARGET,used_as_metadata=c in p.META,
         exclusion_reason='' if c in p.NUM+p.CAT else policy.loc[c,'reason']) for c in d])
    save('missing_value_summary',[dict(feature=c,train_missing=t[c].isna().sum(),
        test_missing=test[c].isna().sum(), strategy='median' if c in p.NUM else
        'most_frequent' if c in p.CAT else 'no imputation',fallback_only=not d[c].isna().any()
        and c in p.NUM+p.CAT) for c in d])
    nums = []
    for c in p.NUM:
        s = t[c]
        a,m,b = s.quantile([.25,.5,.75])
        extreme = (s<a-3*(b-a)) | (s>b+3*(b-a))
        nums.append(dict(feature=c,count=s.count(),mean=s.mean(),std=s.std(),minimum=s.min(),
            maximum=s.max(),median=m,Q1=a,Q3=b,missing=s.isna().sum(),unique=s.nunique(),
            skewness=s.skew(),high_skew=abs(s.skew())>1,constant=s.nunique()==1,
            near_constant=s.value_counts(normalize=True).max()>=.99,negative=(s<0).sum(),
            infinite=np.isinf(s).sum(),extreme_count=extreme.sum(),review_ids=' '.join(map(str,t.row_id[extreme]))))
    save('numerical_feature_summary',nums)
    corr = t[p.NUM].corr()
    corr.rename_axis('feature').to_csv(OUT/'D4_correlation_matrix.csv',index_label='feature_'+STATUS)
    rows,rare,unseen,encoding = [],[],[],[]
    for c in p.CAT:
        counts = t[c].value_counts()
        new = test.loc[~test[c].isin(counts.index),c].value_counts()
        low = counts[counts<5]
        rows.append(dict(feature=c,unique=len(counts),most_frequent=counts.index[0],
            frequencies=json.dumps(counts.to_dict()),missing=t[c].isna().sum(),rare=len(low),
            high_cardinality=len(counts)>50))
        rare.extend(dict(feature=c,category=k,train_count=v) for k,v in low.items())
        unseen.extend(dict(feature=c,category=k,test_count=v) for k,v in new.items())
        encoding.append(dict(feature=c,original_unique=d[c].nunique(),train_unique=len(counts),
             one_hot_columns=len(counts),rare=len(low),unseen=len(new),unseen_rows=new.sum(),
             train_zero_fraction=1-1/len(counts)))
    save('categorical_feature_summary',rows)
    save('rare_categories',rare)
    save('unseen_categories',unseen)
    save('encoding_summary',encoding)
    sets = {k:sum(p.get_feature_columns(k),[]) for k in 'ABC'}
    (OUT/'D4_feature_sets.json').write_text(json.dumps(dict(status=STATUS,feature_sets=sets,
        default_target=p.TARGET[1],alternative_targets=p.TARGET[::2]),indent=2),encoding='utf8')
    save('feature_set_comparison',[dict(feature_set=k,purpose=purpose,inputs=len(sets[k]),
         removed=', '.join(c for c in sets['A'] if c not in sets[k]))
         for k,purpose in zip('ABC',['Full baseline','Reduced','Vehicle-only ablation'])])
    return corr


def plots(t, corr, folds, scaled):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                         'axes.labelcolor':'#203853','axes.titlecolor':'#203853'})
    def finish(fig,title,name):
        fig.suptitle(title,fontsize=16,fontweight='bold',color='#173654')
        fig.text(.5,.02,f'{STATUS.upper()}   /   Training data only   /   n = {len(t)}',
                 ha='center',color='#546778')
        fig.tight_layout(rect=(.02,.06,.98,.95))
        fig.savefig(FIG/f'D4_{name}.png',dpi=300)
        plt.close(fig)

    labels = ['Year','Age','Engine size','Mileage','Annual mileage','Asking price']
    units = ['year','years','L','km','km/year','RM']
    fig,ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(corr,cmap='RdBu',vmin=-1,vmax=1)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(labels,rotation=30,ha='right')
    ax.set_yticklabels(labels)
    for (i,j),v in np.ndenumerate(corr.values):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.6 else '#122641')
    fig.colorbar(im,ax=ax,label='Pearson r')
    finish(fig,'Correlation between numerical inputs','correlation_heatmap')
    fig,axes = plt.subplots(2,3,figsize=(12,7))
    for ax,c,label,u in zip(axes.flat,p.NUM,labels,units):
        ax.hist(t[c],bins=range(int(t[c].min()),int(t[c].max())+2) if c in p.NUM[:2] else 28,
                color=COLORS[1],edgecolor='white')
        ax.set(xlabel=f'{label} ({u})',ylabel='Listings')
        ax.ticklabel_format(style='plain',axis='x')
        ax.locator_params(axis='x',nbins=4)
    finish(fig,'Distribution of vehicle attributes and asking prices','numerical_distributions')
    fig,axes = plt.subplots(3,2,figsize=(10,8))
    for pair,i in zip(axes,[1,3,5]):
        for j,ax in enumerate(pair):
            ax.hist(scaled[:,i] if j else t[p.NUM[i]],bins=28,color=COLORS[j],edgecolor='white')
            ax.set(xlabel=labels[i]+(' (z-score)' if j else f' ({units[i]})'),ylabel='Listings')
            ax.ticklabel_format(style='plain',axis='x')
    finish(fig,'Original units and standardized values','scaling_comparison')
    fig,ax = plt.subplots(figsize=(9,5))
    counts = t[p.CAT].nunique().sort_values()
    bars = ax.barh(counts.index.str.replace('_',' '),counts,color=[COLORS[0]]*6+[COLORS[1]])
    ax.bar_label(bars,padding=4)
    ax.set(xlabel='Distinct training categories',ylabel='Feature',xlim=(0,1.12*counts.max()))
    finish(fig,'Categorical inputs by number of levels','categorical_cardinality')
    fig,ax = plt.subplots(figsize=(9,5))
    for i,label in enumerate(p.LABELS):
        vals = [r[label] for r in folds if r['threshold_pct']==15]
        bars = ax.bar(np.arange(1,len(vals)+1)+.25*(i-1),vals,.24,color=COLORS[i],label=label)
        ax.bar_label(bars,padding=2)
    ax.legend(ncol=3,loc='upper center',frameon=False)
    ax.set(xlabel='Validation fold',ylabel='Listings',ylim=(0,ax.get_ylim()[1]*1.22))
    finish(fig,'Validation classes at the ±15% threshold','cv_class_distribution')

