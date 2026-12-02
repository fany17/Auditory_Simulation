"""D35 figure7 only: synthetic valid-tail geometry, preserving original V01."""
import hashlib
import json
import os
from pathlib import Path
os.sched_setaffinity(0,[0,1,2,3])
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202')


def run():
    out=ROOT/'figure_geometry_v02';out.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(12,5.2))
    for left in [0,320,640]:axes[0].broken_barh([(left,320)],(1,1),facecolors='#88CCEE',edgecolors='white')
    axes[0].broken_barh([(186,512)],(0,.6),facecolors='#4477AA');axes[0].set_xlim(0,960)
    axes[0].set_yticks([.3,1.5],['One512 target span','Global320 EEG inputs']);axes[0].set_xlabel('Record-local sample index; illustrative phase')
    axes[0].set_title('No prediction Hann mixing; original supervision Hann mask retained; EEG future up to319points')
    n=1121;prefix=n//320*320;valid_stop=((n-192)//96)*96+191;tail_start=n-320
    assert (prefix,tail_start,valid_stop)==(960,801,1055)
    axes[1].broken_barh([(0,prefix)],(1, .6),facecolors='#88CCEE')
    axes[1].broken_barh([(tail_start,320)],(0,.6),facecolors='#EEAA33')
    axes[1].broken_barh([(prefix,valid_stop-prefix)],(2,.6),facecolors='#4477AA')
    axes[1].broken_barh([(valid_stop,n-valid_stop)],(2,.6),facecolors='#dddddd',edgecolors='#777777',hatch='///')
    axes[1].axvline(prefix,c='gray',ls='--',lw=1);axes[1].axvline(valid_stop,c='#AA3377',ls=':',lw=1.3)
    axes[1].text(1007,2.82,'Valid [960,1055)',ha='center',fontsize=9)
    axes[1].text(1088,2.82,'Masked [1055,1121)',ha='center',fontsize=8)
    axes[1].set_xlim(740,1140);axes[1].set_ylim(-.2,3.15)
    axes[1].set_yticks([.3,1.3,2.3],['True EEG tail [801,1121)','Unchanged full320 prefix','Appended predictions: valid / masked'])
    axes[1].set_xlabel('Synthetic N=1121: original positive Hann target support [1,1055); valid tail95points only')
    fig.tight_layout();path=out/'07_NATIVE_PHYSICAL_GEOMETRY_V02.png';fig.savefig(path,dpi=180);plt.close(fig)
    receipt=dict(passed=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),N=n,full320_prefix=prefix,
        true_tail_EEG_input=[tail_start,n],original_Hann_target_support=[1,valid_stop],supervised_tail=[prefix,valid_stop],masked_tail=[valid_stop,n],
        corrected_figure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_V01_preserved=True,
        V01_limitation='N1001 positive Hann support ends at959 exclusive; nominal960:1001 tail contains no legal supervision. V02 uses an actual valid synthetic tail.',
        real_data_reads=0,expert_NN=0,optimizer_updates=0,other_six_figures_changed=False)
    with (out/'COMPLETED.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':run()
