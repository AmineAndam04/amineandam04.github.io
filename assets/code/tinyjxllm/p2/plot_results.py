"""Recreate the results figures and CSV from the exported public W&B metrics.

Requirements: matplotlib, numpy. Run from any directory with Python 3.12+.
Source data: assets/data/tinyjxllm/p2/experiment-results.json (run links and methods included).
"""
from pathlib import Path
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/tinyjxllm-results-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/tinyjxllm-results-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DATA = json.loads((ROOT / 'assets/data/tinyjxllm/p2/experiment-results.json').read_text())
RUNS = DATA['runs']
OUT = ROOT / 'assets/img/tinyjxllm/p2/results'
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {'fp32': '#52616f', 'fp16': '#276d9b', 'bf16': '#b47718', 'failed': '#b23a43'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5,
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.labelsize': 10.5, 'axes.labelcolor': '#24292f',
    'text.color': '#24292f', 'xtick.color': '#52616f', 'ytick.color': '#52616f',
    'axes.edgecolor': '#c5cdd5', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.axisbelow': True, 'grid.color': '#e5e9ee', 'grid.linewidth': .7,
    'legend.frameon': False, 'svg.fonttype': 'path', 'savefig.facecolor': 'white',
})

def series(run_id, key, max_step=None):
    rows = RUNS[run_id]['history'][key]
    valid = [r for r in rows if r['value'] is not None and (max_step is None or r['step'] <= max_step)]
    return np.array([r['step'] for r in valid]), np.array([r['value'] for r in valid])

def save(fig, name, title, description):
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=.15,
                metadata={'Title': title, 'Description': description,
                          'Creator': 'Amine Andam — tinyjxllm Part 2', 'Date': None})
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print('Created', name, flush=True)

# Keep each model's timing and memory comparisons within its own panel.
fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.3))
fig.subplots_adjust(left=.19, right=.98, bottom=.1, top=.93, wspace=.65, hspace=.52)
for column, (group, title) in enumerate((('baseline', 'Baseline model'), ('large', 'Larger model'))):
    ids=DATA['groups'][group]
    labels=[RUNS[r]['precision'] + (' + cuDNN' if RUNS[r]['cudnn'] else '') for r in ids]
    colors=[COLORS[RUNS[r]['precision']] for r in ids]
    y=np.arange(len(ids))
    for row, (metric, units, subtitle) in enumerate((('time','Minutes','logged run time'), ('memory','GiB','compiled-step memory'))):
        ax=axes[row,column]
        values=[RUNS[r]['metrics']['logged_runtime_s']/60 if metric=='time' else RUNS[r]['memory_analysis']['total_gib'] for r in ids]
        bars=ax.barh(y,values,color=colors,height=.59,linewidth=.6,edgecolor=colors)
        for bar,rid,value in zip(bars,ids,values):
            if RUNS[rid]['cudnn']:
                bar.set_hatch('///')
                bar.set_edgecolor('#34465b')
            label=f'{value:.0f}' if metric=='time' else f'{value:.1f}'
            ax.text(value+max(values)*.035,bar.get_y()+bar.get_height()/2,label,va='center',fontsize=10.5)
        ax.set_title(title+' · '+subtitle,loc='left',pad=12,fontsize=11.3)
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.set_xlim(0,max(values)*1.22)
        ax.set_xlabel(units,labelpad=7)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=9)
save(fig,'precision-time-memory',
     'Precision and cuDNN improve runtime and compiled-step memory',
     'Each panel compares the same model and training settings. The baseline has fp32, fp16, and bf16 runs; fp16 and bf16 also use cuDNN. The larger model compares fp32, bf16, and bf16 with cuDNN. The larger bf16 cuDNN run uses 53 percent less logged time and 52 percent less compiled-step memory than fp32.')

# Show the actual validation histories directly, without emphasizing tiny deltas.
ids=DATA['groups']['baseline']
labels=['fp32','fp16','bf16','fp16 + cuDNN','bf16 + cuDNN']
fig,ax=plt.subplots(figsize=(10.4,4.2))
fig.subplots_adjust(left=.09,right=.97,bottom=.24,top=.88)
handles=[]
for rid,label in zip(ids,labels):
    run=RUNS[rid]
    color=COLORS[run['precision']]
    style='--' if run['cudnn'] else '-'
    x,values=series(rid,'val/loss',max_step=64000)
    ax.plot(x/1000,values,color=color,linestyle=style,linewidth=1.7,alpha=.9)
    handles.append(Line2D([],[],color=color,linestyle=style,linewidth=1.8,label=label))
ax.set_title('Validation loss · same baseline model',loc='left',pad=12)
ax.set_ylabel('Cross-entropy loss')
ax.set_xlabel('Training step (thousands)',labelpad=8)
ax.set_xlim(0,64)
ax.set_xticks([0,16,32,48,64])
ax.grid()
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.01),ncol=5,columnspacing=1.5,fontsize=10)
save(fig,'baseline-validation-loss',
     'Validation loss stays close across precisions',
     'Recorded validation evaluations for the same baseline model in fp32, fp16, and bf16, including cuDNN variants. Every evaluation is shown without smoothing. The curves nearly overlap.')

# FP16 scaling: show the beginning of the run where C=1 fails.
scale_runs=DATA['groups']['scales']
bad=scale_runs[0]['cudnn']
good=[r['cudnn'] for r in scale_runs[1:]]
fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.0))
fig.subplots_adjust(left=.075,right=.98,bottom=.24,top=.85,wspace=.28)
for index,rid in enumerate(good):
    color=COLORS['fp16'];alpha=1 if index==0 else .35
    width=1.8 if index==0 else 1.0
    for ax,key,mult in [(axes[0],'val/loss',1),(axes[1],'train/skipped_frac',100)]:
        x,values=series(rid,key,max_step=8000)
        ax.plot(x/1000,values*mult,color=color,alpha=alpha,linewidth=width)
x,values=series(bad,'val/loss',max_step=8000)
axes[0].plot(x/1000,values,color=COLORS['failed'],marker='o',markersize=4,linewidth=1.8)
x,values=series(bad,'train/skipped_frac',max_step=8000)
axes[1].plot(x/1000,values*100,color=COLORS['failed'],linewidth=1.8)
axes[0].axvline(4,color=COLORS['failed'],linestyle=':',linewidth=1)
axes[0].annotate('C = 1: NaN from step 4,000',xy=(4,2.5),xytext=(4.25,2.72),
                 fontsize=9.5,color=COLORS['failed'],va='center')
axes[0].set_title('Validation loss · first 8,000 steps',loc='left',pad=13)
axes[0].set_ylabel('Cross-entropy loss')
axes[1].set_title('Skipped fp16 updates',loc='left',pad=13)
axes[1].set_ylabel('Skipped updates in each 200-step window (%)')
axes[1].set_ylim(-4,105)
axes[1].set_yticks([0,25,50,75,100])
for ax in axes:
    ax.set_xlim(0,8)
    ax.set_xticks([0,2,4,6,8])
    ax.set_xlabel('Training step (thousands)',labelpad=9)
    ax.grid()
fig.legend(handles=[Line2D([],[],color=COLORS['failed'],linewidth=1.8,label='C = 1'),
                    Line2D([],[],color=COLORS['fp16'],linewidth=1.8,label='C = 1,024'),
                    Line2D([],[],color=COLORS['fp16'],alpha=.35,linewidth=1.8,label='Other tested scales: 2,048–65,536')],
           loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,columnspacing=2.3)
save(fig, 'fp16-loss-scaling',
     'The fp16 run without loss scaling fails',
     'All six runs use the same baseline model and cuDNN attention. With C=1 validation loss becomes nonfinite at step 4000, and skipped updates reach 100 percent in the window ending at step 3800. All five larger tested scales have finite loss and zero recorded skipped updates.')

# A small, readable export of all 29 runs for readers who want the numbers.
CSV = ROOT/'assets/data/tinyjxllm/p2/experiment-summary.csv'
CSV.parent.mkdir(parents=True,exist_ok=True)
fields=['run_id','run_name','precision','attention','extra_flags','parameters','width','context','layers','loss_scale',
        'logged_runtime_seconds','compiler_total_gib','final_validation_loss','median_training_tokens_per_second',
        'skipped_updates_percent','run_url']
with CSV.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for run in RUNS.values():
        c,m=run['config'],run['metrics']
        writer.writerow(dict(zip(fields,[run['id'],run['name'],run['precision'],'cuDNN' if run['cudnn'] else 'default',
            not run['noflags'],run['parameter_count'],c['d_model'],c['context_length'],c['num_layers'],run['effective_loss_scale'],
            m['logged_runtime_s'],run['memory_analysis']['total_gib'],m['final_validation_loss'] if m['final_validation_loss'] is not None else 'NaN',
            m['median_train_tokens_per_s_after_step_2000'],100*m['skipped_updates_fraction'] if m['skipped_updates_fraction'] is not None else '',run['url']])))
print('Created',CSV.relative_to(ROOT))
