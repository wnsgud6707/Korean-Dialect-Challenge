"""Optional v2 phrase editor; original classification and v1 remain intact."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from improve import ROOT, OUT, edit
from pipeline import Pipeline

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audio',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a new output file')
    report=json.loads((OUT/'evaluation.json').read_text('utf-8'))
    config=report['selected']
    rules_path=OUT/'rules.json'
    rules=json.loads(rules_path.read_text('utf-8'))
    torch.manual_seed(42)
    engine=Pipeline()
    result=engine.run(args.audio)
    result['v1_standard_text']=result['standard_text']
    result['standard_text']=edit(result['transcript'],rules,config['support'],config['confidence'])
    result['version']='standardization-v2-phrase-experimental'
    result['rewrite_mode']='trained_phrase_editor'
    result['editor']=dict(support=config['support'],confidence=config['confidence'],
                        rules_sha256=hashlib.sha256(rules_path.read_bytes()).hexdigest())
    result['timing_note']='Cold single inference, excludes model loading and v2 edit; not a benchmark latency'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',args.output)

if __name__=='__main__':main()
