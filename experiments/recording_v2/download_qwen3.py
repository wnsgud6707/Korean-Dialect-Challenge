import json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];info=json.loads((ROOT/'data/qwen3_model_info.json').read_text('utf-8'))
revision='b968826d9c46dd6066d109eabc6255188de91218';assert info['sha']==revision
out=ROOT/'data/standardization_models/qwen3_8b';out.mkdir(exist_ok=True)
receipt={'model_id':'Qwen/Qwen3-8B','revision':revision,'files':{}}
for entry in info['siblings']:
    name=entry['rfilename']
    if '/' in name or not (name.endswith(('.json','.safetensors')) or name=='merges.txt'):continue
    p=out/name
    if not p.exists():
        tmp=out/(name+'.partial')
        subprocess.run(['curl.exe','--fail','--location','--silent','--show-error','--retry','4','--connect-timeout','30','--max-time','3600',f'https://huggingface.co/Qwen/Qwen3-8B/resolve/{revision}/{name}','-o',str(tmp)],check=True)
        assert tmp.stat().st_size==entry['size']
        if entry.get('lfs'):
            with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==entry['lfs']['sha256']
        tmp.replace(p)
    assert p.stat().st_size==entry['size']
    with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    if entry.get('lfs'):assert digest==entry['lfs']['sha256']
    receipt['files'][name]=digest;print('VERIFIED',name,flush=True)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
