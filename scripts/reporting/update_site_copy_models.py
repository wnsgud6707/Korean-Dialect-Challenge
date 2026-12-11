from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2]
base=ROOT/'artifacts/copy_translation_20261206'
selection=json.loads((base/'test_selection_lock.json').read_text('utf-8'))
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_copy_models_20261206.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
m=re.search(r'const testTranslationScores=(.*?);\n',h);scores=json.loads(m.group(1))
names={'continued':'Whisper turbo + Transformer 추가 학습','copy':'Whisper turbo + 복사·생성 Transformer'}
reports={}
for kind in selection['candidates']:
 out=ROOT/f'data/{kind}_test_20261206'
 check=json.loads((out/'complete.json').read_text('utf-8'))
 assert hashlib.sha256((out/'results.json').read_bytes()).hexdigest()==check['results_sha256'] and check['checkpoint_unchanged']
 r=json.loads((out/'results.json').read_text('utf-8'));reports[kind]=r
 assert r['lock']['checkpoint_sha256']==selection['candidates'][kind]['checkpoint_sha256']
 for split in ('public','hidden'):scores[split][kind+'_transformer']=r['splits'][split]
h=h[:m.start(1)]+json.dumps(scores,ensure_ascii=False)+h[m.end(1):]
add=','.join(json.dumps(k+'_transformer')+':'+json.dumps(names[k],ensure_ascii=False) for k in reports)
h=h.replace('const translationNames={','const translationNames={'+add+',')
start=h.index('<select id="region-model">');end=h.index('</select>',start)
options=''.join(f'<option value="{k}_transformer">{names[k]}</option>' for k in reports)
h=h[:end]+options+h[end:]
h=h.replace('표준어 변환은 다섯 가지 방식을','표준어 변환은 일곱 가지 방식을')
h=h.replace('ASR 입력 학습 모델 추가 평가: 2026.12.05.','ASR 입력 학습 모델 추가 평가: 2026.12.05. 추가 학습·복사 모델 평가: 2026.12.06.')
h=h.replace('복사 기능을 추가한 구조는 아직 포함하지 않습니다.','이 ASR 입력 학습 모델 자체에는 복사 기능을 추가하지 않았습니다.')
panel='''<div class="panel" id="copy-model-study"><h3>구조 응용 · 복사와 생성을 함께 사용</h3><p>ASR 입력 학습 Transformer에 입력 문자를 복사할 수 있는 Attention과 생성·복사 비율을 정하는 gate를 추가했습니다. 새 문자를 생성하는 확률과 입력에서 해당 문자를 복사하는 확률을 합쳐 다음 출력을 결정합니다. 맞는 표현을 유지하면서 필요한 부분만 바꾸려는 구조입니다.</p><p>같은 출발 checkpoint에서 일반 Transformer 추가 학습과 복사 모델을 각각 4 epoch 학습했습니다. 두 실험 모두 Train 21,222개, batch 32, 학습률 0.00005, Seed 42를 사용했습니다. 출발 모델 이상의 Validation BLEU를 유지하는 후보 중 BLEURT가 가장 높은 checkpoint를 선택한 뒤 Test에 평가했습니다.</p><p>Validation에서 일반 추가 학습은 BLEU 49.02·BLEURT 0.70634, 복사 모델은 49.16·0.70629였습니다. 두 모델의 차이가 작으므로 복사 구조의 우월성이 입증됐다고 해석하지 않습니다. Test 결과도 두 모델을 함께 공개합니다.</p><p class="small">참고: <a href="https://aclanthology.org/P17-1099/" target="_blank" rel="noopener noreferrer">Pointer-Generator Networks (See et al., 2017)</a>. 원 논문의 요약 모델을 그대로 재현한 것이 아니라 문자 단위 Transformer에 복사·생성 혼합 아이디어를 적용했습니다. 고정 문자 사전을 사용하며 coverage나 사전 밖 문자를 복사하는 기능은 포함하지 않았습니다. BLEURT는 사람의 의미 보존 평가를 대체하지 않습니다.</p><a href="#/leaderboard">같은 Test에서 비교하기</a></div>'''
start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start);h=h[:end]+panel+h[end:]
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
(base/'combined_leaderboard.json').write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 복사 구조와 추가 학습 비교 — 2026-12-06','','Pointer-Generator의 복사·생성 혼합을 문자 단위 Transformer에 적용했다. 기존 ASR 입력 학습 checkpoint에서 시작하여 구조를 유지한 추가 학습과 복사 모델을 같은 Train, 4 epoch, batch 32, AdamW lr 0.00005로 비교했다.','','Validation BLEU가 출발 모델보다 낮지 않은 후보 중 BLEURT로 선택했다. Test를 보기 전에 두 checkpoint와 선호 모델을 고정했다. Validation에서 선호된 모델은 continued이며 차이는 매우 작다. Test로 설정을 바꾸지 않았다.','','| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |','|---|---:|---:|---:|---:|']
for kind in ['phrase_rules','asr_aware_transformer','continued_transformer','copy_transformer']:
 a,b=scores['public'][kind],scores['hidden'][kind]
 lines.append(f"| {kind} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |")
lines+=['','BLEURT 차이는 통계적 유의성을 검증하지 않았다. 자동 지표 개선을 곧바로 사람의 의미 보존 품질 개선이라고 주장하지 않는다. 고정 문자 사전으로 복사하므로 미등록 문자를 직접 복사하는 기능은 없다. coverage도 구현하지 않았다.','','모델 확률 합, padding 불변성, 미래 토큰 마스킹을 확인했다. 학습·평가 코드와 checkpoint는 별도 보관하고 기존 모델은 유지했다. 로컬 홈페이지만 갱신했으며 Git 업로드는 하지 않았다.','','참고: https://aclanthology.org/P17-1099/']
(ROOT/'reports/copy_translation_2026-12-06.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({s:{k:{x:v[x] for x in ['bleu','bleurt']} for k,v in group.items()} for s,group in scores.items()},ensure_ascii=False,indent=2))
