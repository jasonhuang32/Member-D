from src.D5_model_config import *
import ast
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(name):
    return pd.read_csv(R/f'D5_{name}.csv')

def pairs():
    rows=[]
    for k in ('DT','RF','SVM'):
        g=pd.read_csv(R/'grid_search'/f'D5_{k}_grid_search.csv')
        seen={}
        for _,r in g.iterrows():
            p=ast.literal_eval(r.params)
            w=p.pop('classifier__class_weight')
            seen.setdefault(str(p),{})[w]=r
        for p,pair in seen.items():
            row=dict(model=k,other_parameters=p)
            for metric in ['f1_macro','accuracy']+LABELS:
                a,b=[pair[w]['mean_test_'+metric] for w in W]
                row.update({metric+'_none':a,metric+'_balanced':b,metric+'_delta':b-a})
            rows.append(row)
    return save('class_weight_comparison',rows)

def plots(default,rank,feat,imp,classes,ab,win):
    palette=['#226086','#008477','#C06231']
    def canvas(title,oof=False):
        fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
        ax.set_title(title,loc='left',fontsize=15,pad=14,color='#163952',weight='bold')
        fig.suptitle('PROVISIONAL    /    '+('Training OOF' if oof else 'Cross-Validation Results')+'    /    AIT201   D5',
                     fontsize=10,color='#366655')
        return fig,ax
    def finish(fig,name):
        fig.savefig(F/f'D5_{name}.png',dpi=300)
        plt.close(fig)
    def bars(name,title,d,cols,labels,y='Macro F1',err=None,oof=False):
        fig,ax=canvas(title,oof)
        x=np.arange(len(d))
        width=.76/len(cols)
        for j,c in enumerate(cols):
            ob=ax.bar(x+(j-(len(cols)-1)/2)*width,d[c],width*.95,label=labels[j],color=palette[j],
                      yerr=err,capsize=4)
            if len(cols)<3 and err is None:
                ax.bar_label(ob,fmt='%.3f',padding=3,fontsize=8)
        ax.set(ylim=(0,1.08),ylabel=y,xticks=x,xticklabels=d.index)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False,ncol=len(cols),loc='upper center',bbox_to_anchor=(.5,-.08))
        finish(fig,name)
    d=rank.loc[KEYS]
    bars('default_model_comparison','Default models on the full feature set',default,['cv_accuracy','cv_f1_macro'],['Accuracy','Macro F1'],'Mean score')
    bars('tuned_model_comparison','Tuned classifiers across five folds',d,['cv_f1_macro'],['Mean with one standard deviation'],err=d.cv_f1_macro_std)
    bars('tuning_improvement','Effect of tuning on the selected features',imp,['default','tuned'],['Default','Tuned'])
    bars('feature_set_comparison','Effect of removing model year',feat,['full','reduced'],['A · Full','B · Reduced'])
    bars('generalization_gap','Training and validation scores',d,['train_f1_macro','cv_f1_macro'],['Training','Validation'])
    fig,ax=canvas('Variation in validation scores')
    values=d[[f'fold_{i}' for i in range(1,6)]].values
    ax.boxplot(values.T,showfliers=False)
    for i,v in enumerate(values,1):
        ax.scatter(i+np.linspace(-.11,.11,5),v,color=palette[1],zorder=4)
    ax.set(ylim=(0,1),xticks=range(1,6),xticklabels=KEYS,ylabel='Macro F1 per fold')
    finish(fig,'cv_stability')
    bars('per_class_performance','Recognition by reference class',classes.pivot(index='model',columns='label',values='f1').loc[KEYS],LABELS,LABELS,'Pooled F1',oof=True)
    cm=read('oof_confusion_matrices')
    z=cm[cm.model==win].set_index('reference').loc[LABELS,LABELS].values
    fig,ax=canvas(win+' confusion matrix',True)
    ax.imshow(z,cmap='Blues',vmin=0)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,str(v),ha='center',va='center',fontsize=14,color='white' if v>z.max()*.55 else '#173757')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted class',ylabel='Reference class')
    finish(fig,'best_model_oof_confusion_matrix')
    bars('actual_price_ablation',win+' with fixed hyperparameters',ab.set_axis(['B · With price','C · Without price']),['accuracy','macro_f1'],['Accuracy','Macro F1'],'Mean score')

def table(df):
    cols=list(df.columns)
    def fmt(x):
        return f'{x:.4f}' if isinstance(x,float) else str(x)
    return '\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in
        [cols,['---']*len(cols)]+list(df.itertuples(index=False,name=None)))

def compare():
    default,rank,feat,imp=[read(n).set_index('model') for n in
        ('default_model_comparison','model_comparison','feature_set_comparison','tuning_improvement')]
    classes=read('oof_classification_report').drop(columns='dataset_status')
    ab=read('actual_price_ablation')
    win=rank.index[0]
    plots(default,rank,feat,imp,classes,ab,win)
    weights=pairs().groupby('model',sort=False).mean(numeric_only=True).filter(regex='_delta$')
    best=json.loads((R/'D5_best_hyperparameters.json').read_text())
    metrics='feature_set cv_accuracy cv_precision_macro cv_recall_macro cv_f1_macro cv_f1_macro_std cv_f1_weighted'.split()
    top=rank.loc[win]
    require(win=='GB' and np.isclose(top.cv_f1_macro,.5737694094686164),
            'Results changed. Review interpretation before regenerating this report.')
    cv="""D4 PredefinedSplit preserves Member C's fold IDs 1 through 5. Each validation fold has 154 or 155 rows and at least 28 examples per class. No group crosses folds. All searches use identical positional indices. The sklearn grid columns labelled test refer to validation folds within training.

These folds compare classifiers against fixed out-of-fold (OOF) regression labels. A regression model producing a training label may have seen vehicles in a classifier validation fold. Strict nested evaluation would require Member C to regenerate regression predictions inside each outer partition. The 194 reserved rows played no role in model selection or scoring."""
    (R/'D5_cv_strategy.md').write_text('# Provisional D5 validation\n\n'+cv,encoding='utf8')
    select=f"""Gradient Boosting on full set A reached {top.cv_f1_macro:.4f} mean macro F1 (SD {top.cv_f1_macro_std:.4f}), {top.cv_f1_macro-rank.loc['Dummy','cv_f1_macro']:.4f} above Dummy. Its settings were {best[win]}. The rule favours the highest mean, with balanced accuracy, lower fold SD and fit time resolving exact ties. GB led SVM by only 0.0024. Its balanced accuracy was also higher (0.5688 vs 0.5594) and fold variation lower (0.0415 vs 0.0531). This small margin does not establish statistical superiority. RF had the highest balanced accuracy (0.5754).

Training macro F1 of 0.9529 gives a substantial gap of 0.3791. The strongest class was Fair. Only 72 of 164 Overpriced listings were recovered. These results support a provisional CV choice only.

{table(classes[classes.model==win])}"""
    (R/'D5_model_selection_report.md').write_text('# Provisional selection\n\n'+select,encoding='utf8')
    report=f"""# Deal Checker | D5 classification experiments

HUANG BOWEN · AIT2509019 · AIT201 · **Provisional**

## 1. Objective

Compare five classifiers for Malaysian used-car listings. Measure how removing year, changing class weights, tuning model complexity and withholding the asking price affect recognition of all three deal classes.

## 2. Dataset and classification target

D3 aligned Member B's cars_final attributes and Member C's price predictions by row ID. The provisional CSV contains 968 listings. Of the 774 training listings, 205 are Underpriced, 405 Fair and 164 Overpriced. The target deal_label_15 uses (asking price − predicted price) / predicted price. Values below −15% indicate Underpriced and values above +15% indicate Overpriced. Both boundaries belong to Fair. These reference labels encode regression residuals and have no independent expert validation.

## 3. Experimental setup

{cv}

Seed 42 applies to stochastic estimators. A uses 12 vehicle fields and asking price. B omits year because year plus car age equals 2024. C also omits price. Each fold learns medians, categorical modes and one-hot vocabularies solely from its fitting rows. Unseen categories map to zero within their block. KNN and SVM standardise numeric fields. The classifiers never receive regression estimates, deviations, identifiers, labels, partition information or duplicate price fields.

Macro F1 averages three class F1 values equally. Weighted F1 uses class frequency. Accuracy counts correct labels. Macro precision measures average class prediction reliability and macro recall measures average class coverage, identical here to balanced accuracy. Undefined ratios score zero. Tables give unweighted fold means and population SD unless marked pooled.

## 4. Baseline classifier

The most frequent class was Fair in every fitting fold. Predicting it for every listing yielded 0.5233 accuracy but only 0.2283 macro F1 and zero recall for both minority classes.

## 5. Classification algorithms

- KNN votes among similar listings. Scaling limits domination by large numerical units. An initial sparse Manhattan run failed on string labels in sklearn 1.6.1. All reported KNN runs use dense fold output and exact KD-tree search with unchanged labels and the full grid.
- Decision Tree learns price and age cutoffs and can isolate small subgroups.
- Random Forest averages trees fitted on bootstrap samples with random feature subsets to limit sensitivity to individual splits.
- Gradient Boosting adds shallow trees along the negative loss gradient to learn interacting price and vehicle effects.
- SVM compares linear margins with nonlinear RBF boundaries in the encoded space. Probability estimation was disabled.

## 6. Initial model comparison

{table(default[metrics].reset_index())}

GB led at default settings. KNN improved macro F1 over Dummy despite lower accuracy.

## 7. Feature set comparison

{table(feat.drop(columns='dataset_status').reset_index())}

Differences are B minus A. Dropping year helped KNN, DT and SVM but hurt RF and GB. A deterministic duplicate can change distance weights or which features are considered at tree splits. Each algorithm retained the higher default score. This staged choice leaves feature and parameter interactions unexplored.

## 8. Hyperparameter tuning

GridSearchCV refitted by macro F1. D5_experiment_config.json records every value. The search covered KNN neighbours, distance and votes (24), DT impurity, depth, leaf size and weights (48), RF tree count, depth, feature fraction, leaf size and weights (48), GB stages, rate, depth and subsample (54), and SVM kernel, C, weights and RBF-only gamma (40). All 214 candidates completed 1,070 validation fits, excluding defaults, refits and diagnostics.

{table(pd.DataFrame([dict(model=k,parameters=str(best[k])) for k in KEYS]))}

{table(imp.drop(columns='dataset_status').reset_index())}

The comparison holds the selected inputs fixed. SVM gained most. The best linear score was 0.5221. RBF maxima at C of 0.1, 1, 10 and 100 were 0.4511, 0.4997, 0.5266 and 0.5714. Higher C penalises training errors more. Gamma 1 creates very local boundaries and peaked at 0.3066, compared with 0.5714 for the broader gamma 0.01. These maxima allow other settings to vary.

## 9. Class imbalance analysis

The majority class outnumbers the smallest by 2.47 to 1. The table averages balanced minus unweighted scores for matched configurations (24 DT, 24 RF, 20 SVM). Class columns show recall changes.

{table(weights.reset_index())}

Balanced weighting improved mean minority recall at the expense of Fair recall and overall accuracy. It benefited macro F1 on average, although the best SVM was unweighted. KNN and GB used no class weights. No resampling was applied.

## 10. Optimised model comparison

{table(rank[metrics].reset_index())}

GB outscored RF on macro F1 by 0.0086, with less variation. RF recovered more minority listings, which explains its stronger balanced accuracy.

## 11. Generalisation and overfitting analysis

{table(read('generalization_analysis').drop(columns='dataset_status'))}

All five show potential overfitting. Three-neighbour distance voting reproduces training labels yet gives the weakest validation result. DT reached depth 10 with 151 leaves on refit. Its small fold SD coexists with a large gap. RF improved validation performance over DT but varied more. GB's 200 stages fit the training data closely. SVM has the smallest gap, though its high C and fold spread still warrant caution. No tuned classifier shows the combination of weak training and weak validation typical of severe underfitting.

## 12. Per-class performance

{table(classes)}

{table(read('oof_model_comparison').drop(columns='dataset_status'))}

Pooled OOF scores combine predictions for all 774 rows before calculating metrics. Mean fold scores average five separate calculations. GB misclassified 88 Underpriced and 81 Overpriced cases as Fair. RF achieved stronger minority recall, while SVM had the highest Overpriced F1. The full count matrices are in D5_oof_confusion_matrices.csv.

## 13. Ablation study

{table(ab.drop(columns='dataset_status'))}

To isolate asking price, both variants omit year. Removing price lowered GB macro F1 by 0.1648. Both use the same settings selected on A. This measures dependence on price for one configuration and does not compare two separately optimised systems.

## 14. Best model selection

{select}

## 15. Limitations

Only 774 training rows cover 182 model names, 130 with fewer than five observations. Sparse levels complicate transfer to unfamiliar models. Regression errors can change the pseudo-labels. Cross-stage dependence remains possible and reuse of selection folds can inflate OOF performance. The independent test set remains unevaluated.

B should verify three duplicate rows beyond first occurrences, 25 model-name differences and the 2024 versus 2026 age convention. C should supply the source hash, indexing and group construction, group-excluded OOF fitting evidence, fold-local preprocessing, test isolation and exclusion of target proxies.

## 16. Readiness for Task D6

The provisional pipelines reload and reproduce training predictions. Formal evaluation remains on hold pending source confirmation. Revalidate changed inputs and rerun affected stages before freezing a final candidate. No independent predictions were made.
"""
    (R/'D5_model_training_report.md').write_text(report,encoding='utf8')

