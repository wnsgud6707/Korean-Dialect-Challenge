"""Publish measured local Conformer scores only, never upload."""
from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/conformer_tests_20261206'
report=json.loads((out/'results.json').read_text('utf-8'))
receipt=json.loads((out/'complete.json').read_text('utf-8'))
assert receipt['checkpoints_unchanged'] and receipt['results_sha256']==hashlib.sha256((out/'results.json').read_bytes()).hexdigest()
names={'conformer_ctc':'XLS-R + Conformer CTC·치환 규칙','conformer_direct':'XLS-R + Conformer·Transformer Decoder'}
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_conformer_20261206.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
match=re.search(r'const testTranslationScores=(.*?);\n',h);scores=json.loads(match.group(1))
for split in ('public','hidden'):
    assert set(report['splits'][split])==set(names)
    scores[split].update(report['splits'][split])
h=h[:match.start(1)]+json.dumps(scores,ensure_ascii=False)+h[match.end(1):]
if 'id="conformer-experiments"' not in h:
    h=h.replace('const translationNames={','const translationNames={'+','.join(json.dumps(k)+':'+json.dumps(v,ensure_ascii=False) for k,v in names.items())+',')
    start=h.index('<select id="region-model">');end=h.index('</select>',start)
    h=h[:end]+''.join(f'<option value="{k}">{v}</option>' for k,v in names.items())+h[end:]
    panel='''<div class="panel" id="conformer-experiments"><h3>Conformer 비교</h3><p>XLS-R 음성 특징을 그대로 사용하고, 학습하는 음성 처리부를 Conformer로 바꿨습니다. CTC로 방언을 전사한 뒤 치환 규칙을 적용하는 방식과, Transformer Decoder로 표준어를 직접 생성하는 방식을 비교했습니다.</p><p>Conformer 2층 · 차원 192 · Attention head 4개 · 합성곱 kernel 15. 두 Feed-forward 층에 0.5 잔차 계수를 적용하고 Attention과 depthwise 합성곱을 결합했습니다. 원 논문과 달리 절대 위치 인코딩과 프레임별 LayerNorm을 사용했습니다. 원 논문 성능의 재현이나 XLS-R 전체 미세조정 결과는 아닙니다.</p><p>각각 Train 21,222개로 16 epoch 학습하고 Validation 3,120개의 BLEU로 checkpoint를 선택했습니다. 이후 Public 3,043개와 Hidden 3,058개 전체를 평가했습니다. 기존 모델과 학습 데이터·평가 방법은 같지만 파라미터 수까지 동일한 비교는 아닙니다.</p><p><a href="https://arxiv.org/abs/2005.08100" target="_blank" rel="noopener noreferrer">Conformer 원 논문</a> · <a href="#/leaderboard">Test 결과 보기</a></p></div>'''
    start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start)
    h=h[:end]+panel+h[end:]
h=h.replace('표준어 변환은 열 가지 방식을','표준어 변환은 열두 가지 방식을')
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
(out/'combined_leaderboard.json').write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# Conformer 비교 결과','','고정 XLS-R 특징 위에 Conformer를 학습한 실험. Validation BLEU로 선택한 checkpoint만 Test 평가. 원 논문 그대로의 재현이 아니다.','','| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |','|---|---:|---:|---:|---:|']
for key,name in names.items():
    a,b=scores['public'][key],scores['hidden'][key]
    lines.append(f"| {name} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |")
(ROOT/'reports/conformer_2026-12-06.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Updated local Conformer leaderboard; no Git upload.')
