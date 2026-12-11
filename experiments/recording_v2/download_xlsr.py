import json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
info=json.loads((ROOT/'data/xlsr_model_info.json').read_text('utf-8'))
revision='1a640f32ac3e39899438a2931f9924c02f080a54';assert info['sha']==revision
out=ROOT/'data/standardization_models/xlsr';out.mkdir(exist_ok=True)
receipt={'model_id':'facebook/wav2vec2-xls-r-300m','revision':revision,'files':{}}
for entry in info['siblings']:
 name=entry['rfilename']
 if name not in ('config.json','preprocessor_config.json','pytorch_model.bin'):continue
 p=out/name
 if not p.exists():
  partial=out/(name+'.partial')
  subprocess.run(['curl.exe','--fail','--location','--silent','--show-error','--retry','3',f'https://huggingface.co/facebook/wav2vec2-xls-r-300m/resolve/{revision}/{name}','-o',str(partial)],check=True)
  assert partial.stat().st_size==entry['size']
  if entry.get('lfs'):assert hashlib.file_digest(partial.open('rb'),'sha256').hexdigest()==entry['lfs']['sha256']
  partial.replace(p)
 digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 if entry.get('lfs'):assert digest==entry['lfs']['sha256']
 receipt['files'][name]=digest;print('verified',name,flush=True)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
