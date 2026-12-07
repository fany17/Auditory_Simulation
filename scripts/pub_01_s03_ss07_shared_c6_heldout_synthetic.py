"""D42 V02 supplemental mock blocks exercise the actual runtime group helper."""
import hashlib
import json
from pub_01_s03_ss07_shared_c6_heldout_run import group_summary
from pub_01_s03_ss07_shared_c6_heldout import ROOT

def run():
    old=ROOT/'SYNTHETIC_V01.json';exit=ROOT/'SYNTHETIC_EXIT_V01.json'
    assert json.loads(old.read_text())['passed'] and json.loads(exit.read_text())['exit_code']==0
    rows=[dict(rule='C6',clip='g',subject='a',record='one',r=.2,MSE=.3),dict(rule='C6',clip='g',subject='a',record='one',r=.4,MSE=.5),dict(rule='C6',clip='g',subject='a',record='two',r=.9,MSE=1.),dict(rule='C6',clip='g',subject='b',record='three',r=.1,MSE=.2),dict(rule='C6',clip='h',subject='c',record='other',r=.8,MSE=.9),dict(rule='W3',clip='g',subject='z',record='wrong_role',r=.99,MSE=8.)]
    people,macro=group_summary(rows,'C6','g')
    assert {r['subject'] for r in people}=={'a','b'} and macro['people']==2
    assert next(r for r in people if r['subject']=='a')['blocks']==3
    assert abs(macro['r']-.3)<1e-12 and abs(macro['MSE']-.4)<1e-12
    people_h,macro_h=group_summary(rows,'C6','h');assert len(people_h)==1 and people_h[0]['subject']=='c' and macro_h['people']==1 and macro_h['r']==.8
    return dict(passed=True,actual_runtime_group_summary_called=True,block_column='clip',unequal_record_block_person_macro=True,other_role_and_target_excluded=True,actual_group_participant_counts=[2,1],expected_group_r=.3,expected_group_MSE=.4,prior_interface_synthetic_reused_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),prior_interface_not_rerun=True,scientific_arrays_read=0,T_NN=0,W_NN=0,optimizer_updates=0)
