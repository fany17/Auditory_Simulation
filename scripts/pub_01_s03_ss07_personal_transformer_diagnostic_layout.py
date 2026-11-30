"""Scalar-only layout correction for D29 figure5; retain original v01."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
D=ROOT/'diagnostics_v01'


def rows(name):
    with (D/name).open(newline='') as f:return list(csv.DictReader(f))


def main():
    source=rows('STORY_BY_SEED.csv');persons=rows('PERSON_MEAN3SEED.csv')
    stories=sorted({r['story'] for r in source});seeds=[1024,2026,31415]
    labels=[s.replace('audiobook_','A').replace('podcast_','P') for s in stories]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for j,seed in enumerate(seeds):
        use=[next(r for r in source if int(r['seed'])==seed and r['story']==story) for story in stories]
        for ax,metric in zip(axes[:2],('Transformer_minus_SeaWave_r','Transformer_minus_SeaWave_MSE')):
            ax.scatter(np.arange(len(stories))+(j-1)*.16,[float(r[metric]) for r in use],label=str(seed),s=34)
    for ax in axes[:2]:
        ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(len(stories)),labels)
        ax.set_xlabel('VAL story (A = audiobook, P = podcast)');ax.legend(fontsize=8)
    axes[0].set_ylabel('Personal Transformer minus Sea-Wave r')
    axes[1].set_ylabel('Personal Transformer minus Sea-Wave MSE')
    colors=plt.get_cmap('tab10')
    for i,story in enumerate(stories):
        use=[r for r in persons if r['story']==story]
        axes[2].scatter([float(r['mean3seed_Transformer_minus_SeaWave_r']) for r in use],
                        [float(r['mean3seed_Transformer_minus_SeaWave_MSE']) for r in use],
                        label=f'{labels[i]} (n={len(use)})',color=colors(i),s=23,alpha=.8)
    axes[2].axhline(0,color='black',lw=.7);axes[2].axvline(0,color='black',lw=.7)
    axes[2].set_xlabel('Person mean3seed delta r');axes[2].set_ylabel('Person mean3seed delta MSE');axes[2].legend(fontsize=7)
    fig.suptitle('Descriptive heterogeneity: one VAL story per person; source/person confounds remain',fontsize=10)
    fig.tight_layout();out=D/'05_STORY_PERSON_HETEROGENEITY_V02.png'
    assert not out.exists();fig.savefig(out,dpi=180);plt.close(fig)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    record=dict(change='Only story-axis abbreviation/layout; all values unchanged',
                source_sha256=sha(Path(__file__)),inputs={n:sha(D/n) for n in ('STORY_BY_SEED.csv','PERSON_MEAN3SEED.csv')},
                original_figure_sha256=sha(D/'05_STORY_PERSON_HETEROGENEITY.png'),canonical_figure_sha256=sha(out),
                new_NN_windows=0,new_fits=0)
    with (D/'FIGURE_LAYOUT_V02.json').open('x') as f:json.dump(record,f,indent=2)
    print(record)


if __name__=='__main__':main()
