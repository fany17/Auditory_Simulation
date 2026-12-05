"""D30 figure3 label-only v02; retain original figure/source, no new NN/fit."""
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130')


def main():
    started,cpu=time.monotonic(),time.process_time()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report01'
    with (out/'RESIDUAL_MACRO.csv').open() as f:rows=list(csv.DictReader(f))
    colors={'C':'#CC6677','TT':'#66CCEE','WW':'#AA3377'}
    offsets={'C_2026':(9,-18),'C_31415':(9,14),'C_1024':(6,6),
             'TT_1024':(6,6),'TT_2026':(6,6),'TT_31415':(6,6),
             'WW_1024':(-65,8),'WW_2026':(6,6),'WW_31415':(6,6)}
    fig,ax=plt.subplots(figsize=(9.5,5.5),layout='constrained')
    for r in rows:
        key=r['rule'];x=float(r['residual_corr']);y=float(r['MSE_gain_over_better_component'])
        ax.scatter(x,y,color=colors[key.split('_')[0]],s=42)
        ax.annotate(key,(x,y),xytext=offsets[key],textcoords='offset points',fontsize=8,
                    arrowprops=dict(arrowstyle='-',color='0.6',lw=.5))
    ax.axhline(0,color='0.5',lw=.8)
    ax.set(xlabel='Mean centered residual correlation (blocks -> people)',
           ylabel='Better component MSE - mixture MSE',
           title='Fixed mixtures: residual dependence and actual MSE change')
    ax.spines[['top','right']].set_visible(False)
    dest=out/'03_RESIDUAL_COMPLEMENTARITY_V02.png'
    assert not dest.exists();fig.savefig(dest,dpi=180);plt.close(fig)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    receipt=dict(source_sha256=sha(__file__),input_sha256=sha(out/'RESIDUAL_MACRO.csv'),
                 original_png_sha256=sha(out/'03_RESIDUAL_COMPLEMENTARITY.png'),
                 png_sha256=sha(dest),change='label offsets only; all values unchanged',
                 NN_calls=0,optimizer_updates=0,weight_or_signal_reads=0,
                 elapsed_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu)
    with (out/'LAYOUT_V02.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
