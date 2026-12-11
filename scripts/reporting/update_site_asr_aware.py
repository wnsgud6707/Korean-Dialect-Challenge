from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/asr_aware_test_20261205'
receipt=json.loads((out/'complete.json').read_text('utf-8'))
assert receipt['checkpoint_unchanged'] and hashlib.sha256((out/'results.json').read_bytes()).hexdigest()==receipt['results_sha256']
r=json.loads((out/'results.json').read_text('utf-8'))
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_asr_aware_20261205.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
m=re.search(r'const testTranslationScores=(.*?);\n',h)
scores=json.loads(m.group(1))
for split in ('public','hidden'):scores[split]['asr_aware_transformer']=r['splits'][split]
h=h[:m.start(1)]+json.dumps(scores,ensure_ascii=False)+h[m.end(1):]
h=h.replace("const translationNames={asr_only:","const translationNames={asr_aware_transformer:'Whisper turbo + ASR 입력 학습 Transformer',asr_only:")
h=h.replace('<option value="transformer">Whisper turbo + Transformer</option>','<option value="transformer">Whisper turbo + Transformer</option><option value="asr_aware_transformer">Whisper turbo + ASR 입력 학습 Transformer</option>')
h=h.replace('표준어 변환 네 가지 방식 평가: 2026.12.03.', '표준어 변환 비교: 2026.12.03. ASR 입력 학습 모델 추가 평가: 2026.12.05.')
h=h.replace('표준어 변환은 네 가지 방식을','표준어 변환은 다섯 가지 방식을')
h=h.replace('같은 전사를 네 변환 방식에 입력했고','같은 전사를 모든 변환 방식에 입력했고')
panel='''<div class="panel" id="asr-aware-training"><h3>개선 실험 · 실제 인식 결과로 학습</h3><p>기본 Transformer는 정확한 방언 전사문으로 학습했지만, 실제 입력에는 Whisper의 인식 오류가 섞여 있습니다. 이 차이를 줄이기 위해 Train 음성 21,222개를 Whisper로 전사하고, 그 결과를 표준어 정답으로 바꾸도록 학습했습니다.</p><p>Encoder·Decoder 각 2층의 기본 구조는 유지했습니다. Seed 42, 학습률 0.0003, batch 8로 10 epoch 학습하고 Validation BLEU가 가장 높은 checkpoint를 선택했습니다. Validation BLEU는 48.59입니다. 기존 기본 모델은 batch 128이었으므로 이번 비교만으로 성능 차이 전부를 학습 입력 변경의 효과로 단정하지 않습니다.</p><p>Whisper 가중치는 고정했고, Test에서는 앞선 모델들과 동일한 전사 캐시를 사용했습니다. Test 점수를 보고 추가 학습하거나 설정을 바꾸지 않았습니다. 복사 기능을 추가한 구조는 아직 포함하지 않습니다.</p><a href="#/leaderboard">Test 비교 결과 보기</a></div>'''
start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start)
h=h[:end]+panel+h[end:]
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
save=ROOT/'data/asr_aware_test_20261205/combined_leaderboard.json'
save.write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
print('Updated local leaderboard with fifth model.')
