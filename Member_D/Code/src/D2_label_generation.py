from decimal import Decimal
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from D1_data_validation import BASE, FIG, OUT, save

LABELS = ['Underpriced', 'Fair', 'Overpriced']
COLORS = ['#16796E', '#345A91', '#BE5729']
THRESHOLDS = (10, 15, 20)


def deviation(actual, predicted):
    a, b = Decimal(str(actual)), Decimal(str(predicted))
    if not (a.is_finite() and b.is_finite() and a > 0 and b > 0):
        raise ValueError('Prices must be positive and finite')
    return (a-b)/b


def generate_deal_label(price_deviation, threshold):
    x, t = Decimal(str(price_deviation)), Decimal(str(threshold))
    if not (x.is_finite() and t.is_finite() and t >= 0):
        raise ValueError('Invalid deviation or threshold')
    return LABELS[0] if x < -t else LABELS[2] if x > t else LABELS[1]


def boundary_tests():
    for k in THRESHOLDS:
        t = Decimal(k)/100
        for a, expected in zip([100-k-0.001,100-k,100,100+k,100+k+0.001,50,150],
                               [0,1,1,1,2,0,2]):
            if generate_deal_label(deviation(a,100),t) != LABELS[expected]:
                raise AssertionError((k,a))
    for b in (0,-1,np.inf,-np.inf,np.nan):
        try:
            deviation(100,b)
        except ValueError:
            continue
        raise AssertionError(b)


def distribution(df):
    rows = []
    for split, block in [('all',df), *df.groupby('split')]:
        for k in THRESHOLDS:
            counts = block[f'deal_label_{k}'].value_counts().reindex(LABELS,fill_value=0)
            if counts.sum()!=len(block):
                raise ValueError('Missing or unknown class')
            ratio = counts.max()/counts.min() if counts.min() else np.inf
            for label, count in counts.items():
                rows.append(dict(split=split,threshold_pct=k,label=label,count=count,
                                 total=len(block),percent=100*count/len(block),max_min_ratio=ratio))
    return pd.DataFrame(rows)


def chart(title, xlabel, ylabel, grid='y'):
    fig, ax = plt.subplots(figsize=(8.4,4.9), constrained_layout=True)
    ax.set_title(title, loc='left', pad=15, fontsize=15, weight='bold',color='#20334A')
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color='#DFE5EC',lw=.7)
    for side in ['top','right']:
        ax.spines[side].set_visible(False)
    return fig,ax


def export(fig,name):
    fig.savefig(FIG/f'D2_{name}.png',dpi=300,facecolor='white')
    plt.close(fig)


def plots(df, total, default):
    fig,ax = chart('Deal labels at ±15%', 'Deal label','Listings')
    bars = ax.bar(LABELS,default['count'],width=.57,color=COLORS)
    ax.bar_label(bars,labels=[f'{r.count} ({r.percent:.1f}%)' for r in default.itertuples()],padding=5)
    ax.set_ylim(0,default['count'].max()*1.18)
    export(fig,'class_distribution')
    for by_split in [False,True]:
        fig,ax = chart('Training and test shares at ±15%' if by_split else 'Deal labels by threshold',
                       'Original split' if by_split else 'Fair price band',
                       'Share of listings' if by_split else 'Listings')
        groups = ['train','test'] if by_split else THRESHOLDS
        x = np.arange(len(groups))
        for j,label in enumerate(LABELS):
            vals = []
            for group in groups:
                sel = df[df.split==group] if by_split else df
                mask = sel[f'deal_label_{15 if by_split else group}']==label
                vals.append(100*mask.mean() if by_split else mask.sum())
            bars=ax.bar(x+(j-1)*.24,vals,.225,color=COLORS[j],label=label)
            ax.bar_label(bars,fmt='%.1f%%' if by_split else '%d',padding=3,fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{g.title()} (n = {(df.split==g).sum()})' if by_split else f'±{g}%' for g in groups])
        if by_split:
            ax.yaxis.set_major_formatter(PercentFormatter())
        ax.set_ylim(0,ax.get_ylim()[1]*1.27)
        ax.legend(frameon=False,ncol=3,loc='upper center')
        export(fig,'train_test_distribution' if by_split else 'threshold_comparison')
    fig,ax = chart('Asking price relative to predicted price','Relative price deviation','Listings')
    values = df.price_deviation*100
    bins = np.arange(np.floor(values.min()/5)*5,np.ceil(values.max()/5)*5+1,5)
    ax.hist(values,bins=bins,color=COLORS[1],edgecolor='white',lw=.7)
    for v,color in [(-15,COLORS[0]),(15,COLORS[2])]:
        ax.axvline(v,color=color,ls='--',lw=2,label=f'{v:+d}% boundary')
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.legend(frameon=False)
    export(fig,'price_deviation_distribution')


def run(p):
    boundary_tests()
    exact = pd.read_csv(BASE/'price_predictions.csv',dtype={'actual_price':str,'predicted_price':str}).sort_values('row_id')
    if exact.row_id.tolist()!=p.row_id.tolist():
        raise ValueError('Price order changed')
    d = p.copy()
    dev = [deviation(a,b) for a,b in zip(exact.actual_price,exact.predicted_price)]
    d['price_deviation'] = list(map(float,dev))
    previous = set()
    for k in THRESHOLDS:
        c = f'deal_label_{k}'
        d[c] = [generate_deal_label(v,Decimal(k)/100) for v in dev]
        fair = set(d.index[d[c]=='Fair'])
        if not previous <= fair:
            raise ValueError('Non-nested Fair bands')
        previous = fair
    stats = distribution(d)
    total = stats[stats.split=='all']
    default = total[total.threshold_pct==15]
    save(default,'D2_class_distribution')
    save(total,'D2_threshold_distribution')
    save(stats[stats.split!='all'],'D2_split_class_distribution')
    plots(d,total,default)
    report = ['# D2 | Deal label generation', '',
              'Relative deviation = (asking price − predicted price) / predicted price. Below −t is Underpriced, above +t is Overpriced. Both boundaries belong to Fair. The labels describe agreement with an estimate and do not establish market value.',
              '', 'The pipeline reads price strings as decimals before classification. Tests passed at equality, both exact boundaries, just outside and well outside each band. Zero, negative and nonfinite denominators were rejected. All labels are valid and Fair membership is nested across bands.', '',
              '| Split | Band | Underpriced | Fair | Overpriced | Largest / smallest |','|---|---:|---:|---:|---:|---:|']
    for (s,k),block in stats.groupby(['split','threshold_pct']):
        cells = ' | '.join(f'{r.count} ({r.percent:.2f}%)' for r in block.itertuples())
        report.append(f'| {s} | ±{k}% | {cells} | {block.max_min_ratio.iloc[0]:.2f} |')
    smallest = stats[stats.split=='test'].sort_values('count').iloc[0]
    report += ['', 'Fair is the largest class overall at every band. It gains an absolute majority at ±15% and ±20%. Both tails shrink, with Overpriced the smaller class overall.',
               f"The smallest test cell is {smallest.label} at ±{smallest.threshold_pct}% (n = {smallest['count']}). One changed decision moves its recall by {100/smallest['count']:.2f} percentage points. Report class support and per-class recall alongside macro F1 in later evaluation. No resampling was applied."]
    (OUT/'D2_label_generation_report.md').write_text('\n'.join(report),encoding='utf8')
    return d,stats


if __name__ == '__main__':
    import D1_data_validation as d1
    run(d1.run()[1])
