"""Create group assignments and LLM request batches from the annotation CSV.

python -m annotation.make_work_batches --template ./output/annotation/airbnb_annotation_template.csv
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--template', default='./output/annotation/airbnb_annotation_template.csv')
    p.add_argument('--batch-size',type=int,default=15)
    p.add_argument('--groups',type=int,default=4)
    a=p.parse_args()
    if a.batch_size<1 or a.groups<1: p.error('batch-size and groups must be positive')
    template=Path(a.template)
    with template.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    parent=template.parent
    assignments=parent/'assignments'; assignments.mkdir(parents=True, exist_ok=True)
    for k in range(a.groups):
        part=[r for i,r in enumerate(rows) if i%a.groups==k]
        with (assignments/f'part_{k+1}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(part)
    batchdir=parent/'llm_batches';batchdir.mkdir(parents=True, exist_ok=True)
    for i,start in enumerate(range(0,len(rows),a.batch_size),start=1):
        batch=[{'sentence_id':r['sentence_id'],'text':r['text']} for r in rows[start:start+a.batch_size]]
        with (batchdir/f'batch_{i:03d}.json').open('w',encoding='utf-8') as f:
            json.dump(batch,f,ensure_ascii=False,indent=2);f.write('\n')
    print(f'Created {a.groups} group files and {(len(rows)+a.batch_size-1)//a.batch_size} LLM batches in {parent}')

if __name__=='__main__': main()
