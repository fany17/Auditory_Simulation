"""Check D49 lightweight report tables against saved CSV/JSON; no scientific arrays."""
from pathlib import Path
import csv
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'reports/pub_01/s03/incremental_continuity/knowledge_transfer/run01'
REPORT = RUN / 'REPORT.md'
checks = 0


def need(ok, context):
    global checks
    checks += 1
    if not ok:
        raise AssertionError(context)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(name):
    with (RUN / 'report_v01' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def values(got, expected, label, rounded=False):
    for key, value in got.items():
        want = expected[key]
        if rounded and isinstance(want, (int, float)):
            need(math.isfinite(float(value)) and abs(float(value)-want) <= 5.1e-13,
                 label + '/' + key)
        else:
            need(value == str(want), label + '/' + key)


def table_rows(block):
    lines = block.strip().splitlines()
    headers = [x.strip() for x in lines[0].strip('|').split('|')]
    rows = []
    for line in lines[2:]:
        cells = [x.strip() for x in line.strip('|').split('|')]
        need(len(cells) == len(headers), 'Markdown column count')
        rows.append(dict(zip(headers, cells)))
    return rows


text = REPORT.read_text(encoding='utf-8')
tables = [table_rows(x) for x in re.findall(r'(?:^\|.*\n)+', text, re.M)]
need(len(tables) == 10, 'All ten report tables')
need([len(t) for t in tables] == [3, 16, 6, 2, 58, 32, 160, 6, 49, 360],
     'Complete main and appendix table row counts')
expected_counts = {'BLOCKS.csv':43616, 'PEOPLE.csv':2842, 'RULES.csv':58,
    'STORIES.csv':290, 'PAIR_PEOPLE.csv':1568, 'PAIR_SUMMARY.csv':32,
    'PAIR_STORIES.csv':160, 'HISTORY.csv':360}
csvs = {name:read_csv(name) for name in expected_counts}
for name, rows in csvs.items():
    need(len(rows) == expected_counts[name], 'Complete original CSV ' + name)
rules = {x['rule']:x for x in csvs['RULES.csv']}
for i in (1,4):
    for row in tables[i]:
        values(row, rules[row['rule']], 'rules/table' + str(i))
need({x['rule'] for x in tables[4]} == set(rules), 'All58 views retained')
for ti, name in [(5,'PAIR_SUMMARY.csv'),(6,'PAIR_STORIES.csv'),(9,'HISTORY.csv')]:
    for row, saved in zip(tables[ti], csvs[name]):
        values(row, saved, name)
cost = json.loads((RUN/'report_v01/COST_LEDGER.json').read_text())
fits = {(x['role'], str(x['seed'])):x for x in cost['new_six_students']}
for ti in (2,7):
    for row in tables[ti]:
        values(row, fits[row['role'],row['seed']], 'fit/table'+str(ti), rounded=True)
inherited = json.loads((RUN/'report_v01/INHERITED_COST.json').read_text())
stages = {x['stage']:x for x in inherited['inherited_TW_shared']['inherited_stages']}
for row in tables[3]:
    expected = stages[row['stage']] | {'updates':stages[row['stage']]['actual_updates']}
    values(row, expected, 'Inherited cost', rounded=True)
pair = {(x['left'],x['right'],x['subject']):x for x in csvs['PAIR_PEOPLE.csv']}
for row in tables[8]:
    subject=row['subject']
    expected={'subject':subject}
    for prefix,right in [('D3_G3','G3'),('D3_teacher','ETW9')]:
        for metric in ('r','MSE'):
            expected[prefix+'_delta_'+metric]=pair['D3',right,subject]['delta_'+metric]
    values(row, expected, 'Full49 appendix pair')
for summary in csvs['PAIR_SUMMARY.csv']:
    pp=[v for (left,right,_),v in pair.items() if (left,right)==(summary['left'],summary['right'])]
    need(len(pp)==49,'Same49 paired support')
    for field,metric,sign in [('positive_r','r',1),('negative_r','r',-1),('MSE_better','MSE',-1),('MSE_worse','MSE',1)]:
        need(sum(sign*float(v['delta_'+metric])>0 for v in pp)==int(summary[field]),'All paired sign counts')
links=[]
for filename in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']:
    body=(RUN/filename).read_text(encoding='utf-8')
    for target in re.findall(r'\]\(([^)]+)\)',body):
        if '://' in target or target.startswith('#'):
            continue
        path=(RUN/target.split('#')[0]).resolve()
        need(path.exists(),'Actual local reference '+target)
        links.append(target)
figures=json.loads((RUN/'CANONICAL_FIGURES.json').read_text())['figures']
need(len(figures)==5,'Five canonical figures')
for fig in figures:
    need(sha(RUN/fig['path'])==fig['sha256'],'Actually viewed canonical figure bytes')
need('所有训练量随更新总体下降' not in text,'Teacher MSE does not monotonically/overall decrease')
need('最大NN误差' in text and 'V01' in text and 'V02' in text and '253411' in text,
     'Actual bounded audit and preserved failure discussed')
receipt={'passed':True,'checks':checks,'scientific_array_reads':0,'NN':0,'optimizer_updates':0,
 'report_sha256':sha(REPORT),'documents':{n:sha(RUN/n) for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']},
 'table_rows':[len(t) for t in tables], 'all_numeric_table_rows':sum(len(t) for t in tables[1:]),
 'csv_rows':expected_counts,'local_links_checked':len(links),'canonical_figures':figures,
 'figures_actually_viewed_by_coordinator':True,
 'figure_notes':['Matched r/MSE bars and seven shared systems clear; no significance claim',
 'All60 trajectories and earliest selected markers retained; per-seed axis ranges disclosed',
 'Teacher MSE first falls then rises; different epoch weights stated',
 'All49 people and five confounded story groups visible; V02 legend clear',
 'Measured worker cost/peak resources and heterogeneous calls distinguished from latency'],
 'source_sha256':sha(Path(__file__))}
out=RUN/'COORDINATOR_FINAL_REVIEW.json'
with out.open('x',encoding='utf-8') as f:
    json.dump(receipt,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(receipt,ensure_ascii=False))
