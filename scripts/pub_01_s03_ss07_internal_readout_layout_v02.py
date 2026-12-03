"""Only figure5 layout: separate nominal dimensions from sub-unit selected df."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_internal_representation_readout_20261203')
def run():
    assert json.loads((ROOT/'EXIT.json').read_text())['exit_code']==0
    out=ROOT/'figure_layout_v02';out.mkdir(exist_ok=False)
    with (ROOT/'NORMAL_EQUATIONS.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));roles=['P','T','W','TW'];colors=['#4c78a8','#e45756','#54a24b','#f58518'];labels=['P2','T64','W32','TW96']
    axes[0].bar(range(4),[2,64,32,96],color=colors);axes[0].set_ylabel('Nominal non-intercept feature dimension');axes[0].set_title('Different feature capacity')
    stats={}
    for i,role in enumerate(roles):
        values=[float(r['effective_df']) for r in rows if r['kind']=='outer' and r['role']==role];assert len(values)==12
        axes[1].scatter(np.full(12,i),values,c=colors[i],s=27,alpha=.7);stats[role]=dict(minimum=min(values),maximum=max(values),fits=12)
    axes[1].set_ylabel('Ridge effective df (intercept excluded)');axes[1].set_title('Selected outer fits; 12 dots per role');axes[1].set_ylim(0,max(v['maximum'] for v in stats.values())*1.12)
    for ax in axes:ax.set_xticks(range(4),labels);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Nominal dimension and effective df shown on separate axes; no capacity-matching claim');fig.tight_layout();fig.savefig(out/'05_EFFECTIVE_CAPACITY_V02.png',dpi=180,bbox_inches='tight');plt.close(fig)
    (out/'COMPLETED.json').write_text(json.dumps(dict(passed=True,figure=5,original_V01_preserved=True,scalar_values_changed=False,scientific_array_reads=0,NN=0,refits=0,selected_df=stats),indent=2)+'\n')
if __name__=='__main__':run()
