from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
path = root / 'submission/Team_박준형_202020733.html'
html = path.read_text(encoding='utf-8')
backup = root / 'scripts/reporting/site_before_translation_metrics_20261202.html'
if not backup.exists():
    backup.write_text(html, encoding='utf-8')

def replace(old, new):
    global html
    assert old in html, old
    html = html.replace(old, new)

replace('지역 분류는 Macro F1, 표준어 변환은 문자 오류율(CER)로 따로 평가합니다.', '지역 분류는 Macro F1, 표준어 변환은 BLEU로 평가합니다. 원래 뜻이 잘 전달되는지도 별도로 살펴봅니다.')
replace('<span class="metric">CER ↓ · WER ↓</span>', '<span class="metric">BLEU ↑ · 의미 보존 평가</span>')
replace('<h3>Validation 모델 비교</h3>', '<h3>초기 모델 선택 기록</h3><p>아래는 기존 CER 기준으로 모델을 선택했을 때의 결과입니다. 새 BLEU 평가 결과와는 구분해 참고해 주세요.</p>')
replace('<td class="highlight">CER ↓</td><td>WER · 지역별 CER</td>', '<td class="highlight">BLEU ↑</td><td>의미 보존 · 표준어 표현의 자연스러움 (평가 방식 검증 중)</td>')
start = html.index('<h4>CER · WER</h4>')
end = html.index('</div><div class="panel"><h3>처리 시간', start)
html = html[:start] + '''<h4>BLEU · 표준어 변환의 주 지표</h4><p>모델이 출력한 표준어 문장을 정답 문장과 비교해 단어와 구절이 얼마나 일치하는지 평가합니다. 점수가 높을수록 좋으며, 문장별 점수의 평균이 아닌 평가 데이터 전체의 corpus BLEU를 사용합니다. 점수는 0–100 척도로 표시하며 정확도(%)를 뜻하지 않습니다.</p><p>한국어의 띄어쓰기와 토큰 분리 방식에 따라 점수가 달라질 수 있습니다. 정규화·토큰화·계산 도구의 버전을 고정한 평가 코드를 준비 중이며, 설정과 baseline 재평가 결과를 함께 공개할 예정입니다.</p><h4>의미 보존 · 원래 뜻을 그대로 전달했나요?</h4><p>표현이 달라도 인물, 행동, 숫자, 부정 표현 등 핵심 내용이 유지됐는지 살펴봅니다. 예를 들어 “약을 먹지 않았다”를 “약을 먹었다”로 바꾸면, 단어가 대부분 같더라도 의미를 잘못 전달한 것입니다.</p><p>MinMo의 S-Faithful 평가 방식을 참고해 의미 보존을 평가하고, 방언 표현이 자연스러운 표준어로 바뀌었는지도 따로 확인할 계획입니다. 문어체나 존댓말로 바꿨다는 이유만으로 높은 점수를 주지는 않습니다.</p><div class="note">의미 보존 평가는 검증 중입니다. 평가자와 채점 기준을 고정하고 실제 의미 오류를 구별하는지 확인한 뒤 결과를 공개합니다. 검증 전에는 순위에 반영하지 않습니다. BLEU도 의미의 정확성을 단독으로 보장하지는 않습니다.</div><p class="small">평가 방식 참고: <a href="https://arxiv.org/abs/2501.06282" target="_blank" rel="noopener noreferrer">MinMo 논문</a>. 기존 CER·WER는 초기 실험의 참고 기록으로 남기며 표준어 변환의 순위 기준으로 사용하지 않습니다.</p>''' + html[end:]
replace('recording-v2의 Test 평가 결과입니다. 측정일: 2026.10.25.', 'recording-v2의 Test 평가 결과입니다. 기존 실험: 2026.10.25. 표준어 변환은 BLEU 기준으로 재평가를 준비하고 있습니다.')
replace('<h3>지역별 결과</h3>', '<h3>지역별 기존 실험 결과</h3><p class="small">CER는 초기 실험의 참고값입니다. 새 표준어 변환 순위에는 사용하지 않습니다.</p>')
replace('<th>표준어 CER ↓</th>', '<th>기존 CER ↓ · 참고</th>')
replace('docs/leaderboard_v2_ko.md · scripts/challenge_v2.py', '기존 평가 코드 · BLEU 및 의미 평가 업데이트 준비 중')
start = html.index("let track='classification';function renderScores()")
end = html.index("document.querySelectorAll('[data-track]')", start)
html = html[:start] + '''let track='classification';function renderScores(){
const split=document.getElementById('score-split').value,s=scores[split],c=track==='classification';
document.getElementById('score-caption').textContent=(split==='public'?'Public Test':'Hidden Test')+' · '+s.n.toLocaleString()+'개 · '+(c?'Macro F1 높은 순':'BLEU 높은 순 · 재평가 준비 중');
document.getElementById('score-head').innerHTML='<tr><th>순위</th><th>모델</th><th>'+(c?'Macro F1 ↑':'BLEU ↑')+'</th><th>'+(c?'Accuracy ↑':'의미 보존 평가')+'</th></tr>';
document.getElementById('score-body').innerHTML='<tr><td>'+(c?'1':'—')+'</td><td>'+(c?'Wav2Vec-BERT · Frozen':'Whisper turbo + Phrase rules')+'<span class="pill">BASELINE</span></td><td class="highlight">'+(c?s.f1+'%':'평가 예정')+'</td><td>'+(c?s.acc+'%':'검증 중')+'</td></tr>';
document.getElementById('region-body').innerHTML=s.regions.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'%</td><td>'+r[2]+'%</td></tr>').join('')}
''' + html[end:]
path.write_text(html, encoding='utf-8')
(root / 'site/dist/index.html').write_text(html, encoding='utf-8')
print('Updated two local HTML files; original saved under data/presentation.')
