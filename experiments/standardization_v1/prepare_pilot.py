"""Build local train-only phrase mappings and a balanced validation diagnostic sample."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from baseline_data import load_split,LABELS,digest

def main():
    out=ROOT/'data/standardization_v1'
    out.mkdir(exist_ok=True)
    pairs=defaultdict(Counter); stats={};sample=[]
    for split in ('train','validation'):
        rows,lock=load_split(ROOT/'data/participant_recording_v1',split)
        grouped=defaultdict(list)
        for r in rows:grouped[(r['datasetkey'],r['label_filekey'])].append(r)
        found=[]
        for (key,filekey),group in grouped.items():
            with zipfile.ZipFile(ROOT/f'data/downloads/{key}/{filekey}/labels.zip') as z:
                docs={}
                for row in group:
                    member=row['label_member']
                    if member not in docs:
                        raw=z.read(member)
                        if hashlib.sha256(raw).hexdigest()!=row['label_sha256']:raise ValueError('Label hash mismatch')
                        docs[member]=json.loads(raw)
                    u=docs[member]['utterance'][row['utterance_index']]
                    dialect,standard=u.get('dialect_form'),u.get('standard_form')
                    if not isinstance(dialect,str) or not isinstance(standard,str) or not dialect.strip() or not standard.strip():continue
                    item=dict(sample_id=row['sample_id'],region=row['region'],audio_path=row['audio_path'],
                              dialect=dialect,standard=standard,changed=dialect!=standard,
                              seconds=row['frames']/16000)
                    found.append(item)
                    if split=='train':
                        for word in u.get('eojeolList',[]):
                            a,b=word.get('eojeol'),word.get('standard')
                            if word.get('isDialect') and isinstance(a,str) and isinstance(b,str) and a.strip() and b.strip() and a!=b:
                                pairs[a][b]+=1
        stats[split]=dict(manifest_sha256=lock,total=len(rows),paired=len(found),changed=sum(r['changed'] for r in found))
        if split=='validation':
            rng=random.Random(42)
            for region in LABELS:
                for changed in (True,False):
                    candidates=sorted((r for r in found if r['region']==region and r['changed']==changed),key=lambda r:r['sample_id'])
                    rng.shuffle(candidates)
                    sample.extend(candidates[:2])
    lexicon={}
    for source,counts in pairs.items():
        target,n=counts.most_common(1)[0]
        if n>=2 and n/sum(counts.values())>=.9:lexicon[source]=target
    (out/'train_lexicon.json').write_text(json.dumps(lexicon,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'pilot_validation.json').write_text(json.dumps(sample,ensure_ascii=False,indent=2),encoding='utf-8')
    report=dict(splits=stats,lexicon_entries=len(lexicon),pilot_count=len(sample),seed=42,
                pilot_scope='2 changed + 2 unchanged per region where available; diagnostic, not representative',
                hidden_test_used=False)
    (out/'data_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
