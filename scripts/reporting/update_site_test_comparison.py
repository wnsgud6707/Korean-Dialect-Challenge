from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/basic_translation_test_20261203'
receipt=json.loads((out/'complete.json').read_text('utf-8'))
assert receipt['checkpoints_unchanged']
assert hashlib.sha256((out/'results.json').read_bytes()).hexdigest()==receipt['results_sha256']
r=json.loads((out/'results.json').read_text('utf-8'))
assert all(set(r['splits'][s])=={'asr_only','phrase_rules','gru','transformer'} for s in ['public','hidden'])
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_test_comparison_20261203.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
# Remove the separate validation comparison panel, retaining training descriptions.
start=h.index('<div class="panel" id="basic-model-comparison">')
depth=0
for match in re.finditer(r'<div\b[^>]*>|</div>',h[start:]):
    depth+=-1 if match.group().startswith('</') else 1
    if depth==0:
        h=h[:start]+h[start+match.end():];break
h=h.replace('위 Test 표에는 기존 baseline 결과만 있습니다. 새 변환 모델의 Validation 비교는 이 페이지 아래에 따로 표시합니다. 참가자 결과는 채점 후 반영하며, 방언 분류와 표준어 변환의 순위는 따로 매깁니다.', '표준어 변환은 네 가지 방식을 동일한 Test와 동일한 Whisper 전사로 평가했습니다. 순위는 BLEU 내림차순이며 BLEURT는 참고 지표입니다. 방언 식별 순위는 별도로 표시합니다.')
h=h.replace('recording-v2의 Test 평가 결과입니다. 기존 실험: 2026.10.25. BLEU·BLEURT 재평가: 2026.12.02. 기존 baseline의 저장된 예측으로 계산했습니다.', 'recording-v2의 Test 평가 결과입니다. 표준어 변환 네 가지 방식 평가: 2026.12.03. 방언 식별은 기존 2026.10.25 결과입니다.')
h=h.replace('Validation 비교 결과 보기','Test 리더보드 보기')
h=h.replace('GRU Attention · Transformer 학습 조건과 Validation 비교.', 'GRU Attention · Transformer 학습 조건과 Public·Hidden Test 비교.')
h=h.replace('기본 변환 모델 실험 · 2026.12.02','기본 변환 모델 실험 · 2026.12.03')
h=h.replace('<h3>분류·표준어 변환 처리 시간</h3>','<h3>기존 baseline의 분류·표준어 변환 처리 시간</h3>')
h=h.replace('RTX 4070 12GB · PyTorch 2.6.0+cu124 · batch 1. 분류와 변환을 함께 실행한 시간이며 모델 로딩·녹음·업로드는 제외합니다.', 'RTX 4070 12GB · PyTorch 2.6.0+cu124 · batch 1. 기존 치환 규칙 baseline의 분류·변환 통합 측정값입니다. 새 GRU·Transformer의 지연 시간을 뜻하지 않으며, 이번 점수 평가의 batch 4 처리량과도 다릅니다. 모델 로딩·녹음·업로드는 제외합니다.')
note='<p class="small">2026.12.03 비교에서는 Whisper large-v3-turbo를 batch 4 · greedy decoding · 한국어 전사 · 최대 160개 출력 토큰으로 고정했습니다. 같은 전사를 네 변환 방식에 입력했고, 기존 치환 규칙도 함께 다시 채점했습니다. 과거 batch 1 결과와 수치가 조금 달라질 수 있습니다. GRU·Transformer는 Validation에서 선택한 checkpoint를 그대로 사용했습니다.</p>'
start=h.index('<section class="page" id="leaderboard"');pos=h.index('<div class="panel">',start)
h=h[:pos]+note+h[pos:]
selector='<label class="small">지역별 표준어 변환 모델 <select id="region-model"><option value="phrase_rules">Whisper turbo + 치환 규칙</option><option value="asr_only">Whisper turbo 그대로</option><option value="gru">Whisper turbo + GRU Attention</option><option value="transformer">Whisper turbo + Transformer</option></select></label>'
h=h.replace('<h3>지역별 결과</h3>','<h3>지역별 결과</h3>'+selector)
start=h.index("let track='classification';function renderScores()")
end=h.index("document.querySelectorAll('[data-track]')",start)
script='const testTranslationScores='+json.dumps(r['splits'],ensure_ascii=False)+';\n'
script+='''const translationNames={asr_only:'Whisper turbo 그대로',phrase_rules:'Whisper turbo + 치환 규칙',gru:'Whisper turbo + GRU Attention',transformer:'Whisper turbo + Transformer'};
let track='classification';function renderScores(){
const split=document.getElementById('score-split').value,s=scores[split],c=track==='classification';
document.getElementById('score-caption').textContent=(split==='public'?'Public Test':'Hidden Test')+' · '+s.n.toLocaleString()+'개 · '+(c?'Macro F1 높은 순':'BLEU 높은 순');
document.getElementById('score-head').innerHTML='<tr><th>순위</th><th>모델</th><th>'+(c?'Macro F1 ↑':'BLEU ↑')+'</th><th>'+(c?'Accuracy ↑':'BLEURT ↑ · 참고')+'</th></tr>';
if(c){document.getElementById('score-body').innerHTML='<tr><td>1</td><td>Wav2Vec-BERT · Frozen<span class="pill">BASELINE</span></td><td class="highlight">'+s.f1+'%</td><td>'+s.acc+'%</td></tr>'}
else{const ranked=Object.entries(testTranslationScores[split]).sort((a,b)=>b[1].bleu-a[1].bleu);document.getElementById('score-body').innerHTML=ranked.map(([key,v],i)=>'<tr><td>'+(i+1)+'</td><td>'+translationNames[key]+(key==='phrase_rules'?'<span class="pill">BASELINE</span>':'')+'</td><td class="highlight">'+v.bleu.toFixed(2)+'</td><td>'+v.bleurt.toFixed(4)+'</td></tr>').join('')}
const selected=document.getElementById('region-model').value;
document.getElementById('region-body').innerHTML=s.regions.map(r=>{const v=testTranslationScores[split][selected].per_region[regionKeys[r[0]]];return '<tr><td>'+r[0]+'</td><td>'+r[1]+'%</td><td>'+v.bleu.toFixed(2)+'</td><td>'+v.bleurt.toFixed(4)+'</td></tr>'}).join('')}
document.getElementById('region-model').addEventListener('change',renderScores);
'''
h=h[:start]+script+h[end:]
# Old aggregate variables are no longer used: avoid two conflicting sources of truth.
h=re.sub(r'^const (?:bleuScores|semanticScores)=.*?;\n','',h,flags=re.M)
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
print('Updated main Test leaderboard with all four pipelines; removed Validation panel.')
