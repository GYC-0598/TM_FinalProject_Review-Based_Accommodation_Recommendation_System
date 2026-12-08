"""Run previously trained TF-IDF+LR or BERT ACSA models over selected Airbnb reviews.

Model directories follow the existing project: ./output/models/tfidf and ./output/models/bert.
Never retrains the ABSA model or uses the Airbnb Gold Set for tuning.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict,Counter
from pathlib import Path
import pandas as pd
from recommendation.recommendation_common import ASPECTS, LABELS, fix_surrogates, smoothed_positive_rate, write_json


def sentence_split(text):
    import re
    text=' '.join(fix_surrogates(text).split())
    # Mirrors the original absa_common.split_sentences; if your training repo changed it, keep this in sync.
    return [p.strip() for p in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])',text) if p.strip()]


def load_predictor(backend, model_dir, max_length, batch_size):
    if backend=='tfidf':
        import joblib
        model=joblib.load(model_dir/'model.joblib')  # Only load locally trained trusted joblib files.
        labels=list(model.classes_)
        def predict(pairs):
            texts=[f'Aspect: {a} [SEP] Review: {t}' for t,a in pairs]
            vals=model.predict_proba(texts)
            return [{lab:float(v[labels.index(lab)]) if lab in labels else 0.0 for lab in LABELS} for v in vals]
        return predict
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev=torch.device('cuda' if torch.cuda.is_available() else 'mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu')
    tokenizer=AutoTokenizer.from_pretrained(model_dir)
    model=AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev)
    model.eval()
    print(f'BERT inference device: {dev}')
    mapping=model.config.label2id
    if not all(l in mapping for l in LABELS):
        raise ValueError(f'Unexpected BERT label2id: {mapping}; expected {LABELS}')
    def predict(pairs):
        all_probas=[]
        with torch.inference_mode():
            for start in range(0,len(pairs),batch_size):
                batch=pairs[start:start+batch_size]
                token=tokenizer([t for t,a in batch],[a for t,a in batch],padding=True,
                                truncation=True,max_length=max_length,return_tensors='pt')
                logits=model(**{k:v.to(dev) for k,v in token.items()}).logits
                probs=logits.softmax(-1).cpu().numpy()
                for vec in probs:
                    all_probas.append({lab:float(vec[mapping[lab]]) for lab in LABELS})
        return all_probas
    return predict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=('tfidf','bert','bert_frozen'),required=True)
    p.add_argument('--output-dir',default='./output/recommendation')
    p.add_argument('--model-dir',default=None)
    p.add_argument('--batch-size',type=int,default=16,help='BERT batch size inside chunks')
    p.add_argument('--pair-chunk',type=int,default=256,help='Total ACSA pairs per chunk for memory efficiency')
    p.add_argument('--max-length',type=int,default=192)
    p.add_argument('--no-sentence-split',action='store_true')
    args=p.parse_args();out=Path(args.output_dir)
    df=pd.read_csv(out/'selected_reviews.csv',dtype={'listing_id':'string','review_id':'string'},encoding='utf-8-sig')
    model_dir=Path(args.model_dir or f'./output/models/{args.backend}')
    if not model_dir.exists(): p.error(f'Missing trained model: {model_dir}; copy existing models or pass --model-dir')
    pred=load_predictor(args.backend,model_dir,args.max_length,args.batch_size)
    counts=defaultdict(lambda: {a:Counter() for a in ASPECTS})
    review_counts=Counter(df.listing_id.astype(str))
    pairs=[]; pair_keys=[];total=0
    def flush():
        nonlocal total
        if not pairs:return
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0])) if args.backend == 'bert_frozen' else range(len(pairs))
        predictions=pred([pairs[i] for i in order])
        if len(predictions)!=len(pairs):raise RuntimeError('Wrong number of predictions')
        for i,probs in zip(order,predictions):
            lid, aspect = pair_keys[i]
            label=max(LABELS,key=lambda l:probs[l])
            counts[lid][aspect][label]+=1
        total+=len(pairs)
        if args.backend == 'bert_frozen' and total // 4096 > (total - len(pairs)) // 4096:
            print(f'Encoded {total} aspect pairs', flush=True)
        pairs.clear();pair_keys.clear()
    for row in df.itertuples(index=False):
        lid=str(row.listing_id)
        chunks=[fix_surrogates(row.text)] if args.no_sentence_split else sentence_split(row.text)
        for chunk in chunks:
            for a in ASPECTS:
                pairs.append((chunk,a));pair_keys.append((lid,a))
                if len(pairs)>=args.pair_chunk:flush()
    flush()
    records=[]
    for lid in sorted(review_counts):
        r={'listing_id':lid,'review_count':int(review_counts[lid])}
        for aspect in ASPECTS:
            c=counts[lid][aspect];prefix=aspect.lower().replace('-','_')
            for lab in LABELS:r[f'{prefix}_{lab.lower().replace(" ","_")}']=int(c[lab])
            pos,neg=c['Positive'],c['Negative']
            r[f'{prefix}_opinion_count']=int(pos+neg)
            r[f'{prefix}_score']=round(smoothed_positive_rate(pos,neg),6)
        records.append(r)
    path=out/f'profiles_{args.backend}.csv'
    pd.DataFrame(records).to_csv(path,index=False,encoding='utf-8-sig')
    write_json(out/f'profiles_{args.backend}_manifest.json', {
        'backend':args.backend,'source_selected_reviews':len(df),'inference_pairs':total,'listings':len(records),
        'aspects':list(ASPECTS),'model_dir':str(model_dir),
        'score_definition':'(positive+2)/(positive+negative+4), neutral/missing aspects excluded from opinion counts; no observed sentiment gives 0.5',
        'caution':'This is heuristic opinion aggregation, NOT a direct estimated probability of guest satisfaction; low support needs a warning.',
    })
    print(f'Wrote {path}: {len(records)} listings, {total} aspect pairs')

if __name__=='__main__':main()
