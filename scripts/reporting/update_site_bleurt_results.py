from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
report=json.loads((ROOT/'data/semantic_evaluation_v1/bleurt_full_20261202.json').read_text('utf-8'))
assert set(report['splits'])=={'public','hidden'}
p=ROOT/'submission/Team_박준형_202020733.html'
h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_bleurt_results_20261202.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
h=h.replace('BLEU ↑ · 의미 보존 평가','BLEU ↑ · BLEURT ↑')
h=h.replace('의미 보존 · 표준어 표현의 자연스러움 (평가 방식 검증 중)','BLEURT ↑ · 정답 문장과의 의미 유사도')
start=h.index('<h4>의미 보존 · 원래 뜻을 그대로 전달했나요?</h4>')
end=h.index('</div><div class="panel"><h3>처리 시간',start)
passed,total=report['diagnostic_passes'],report['diagnostic_total']
h=h[:start]+f'''<h4>BLEURT · 정답 문장과 뜻이 얼마나 비슷한가요?</h4><p>BLEURT-20은 모델의 출력과 정답 표준어 문장을 비교하는 학습 기반 평가 지표입니다. 표현이 달라도 의미가 가까운지 평가하는 데 참고하며, 전체 발화 점수의 평균을 표시합니다. 높을수록 좋지만 정확도나 백분율은 아닙니다. BLEU와 합산하지 않고 보조 지표로 제공합니다.</p><p>Public Test 3,043개와 Hidden Test 3,058개를 모두 평가했습니다. 원본 정답·예측 문자열을 토크나이저에 입력했으며, 길이 제한으로 잘린 문장은 없습니다. BLEURT-20의 PyTorch 변환 모델(lucadiliello/BLEURT-20)을 사용했습니다. 원본 TensorFlow 구현과의 수치 일치 여부는 별도로 확인하지 않았습니다.</p><h4>의미 오류를 구별하는지 확인했습니다</h4><p>부정, 숫자, 인물, 시간, 장소, 누락·추가 등을 바꾼 12개 진단 사례에서, 올바른 의역이 잘못 바꾼 문장보다 높은 점수를 받은 경우는 {passed}개였습니다. 숫자·인물 변경과 내용 누락 중 일부는 제대로 구별하지 못했습니다.</p><div class="note">BLEURT가 높아도 의미가 정확하다고 단정할 수 없습니다. 이 진단은 직접 작성한 소수 사례이며 사람의 품질 평가를 대체하지 않습니다. 순위는 BLEU로 정하고 BLEURT는 함께 참고합니다.</div><p class="small">MinMo의 S-Faithful은 사람 또는 LLM이 원문 충실도를 채점하는 별도 방식입니다. 이번 결과는 S-Faithful 점수가 아니며, 표준어 자연스러움도 별도로 채점하지 않았습니다. 참고: <a href="https://github.com/google-research/bleurt" target="_blank" rel="noopener noreferrer">BLEURT</a> · <a href="https://arxiv.org/abs/2501.06282" target="_blank" rel="noopener noreferrer">MinMo</a>. 기존 CER·WER는 초기 실험의 참고값입니다.</p>''' + h[end:]
h=h.replace('BLEU 재평가: 2026.12.02.', 'BLEU·BLEURT 재평가: 2026.12.02.')
h=h.replace("'의미 보존 평가'","'BLEURT ↑ · 참고'")
h=h.replace("(c?s.acc+'%':'검증 중')","(c?s.acc+'%':semanticScores[split].mean.toFixed(4))")
h=h.replace('<th>BLEU ↑</th></tr></thead><tbody id="region-body">','<th>BLEU ↑</th><th>BLEURT ↑ · 참고</th></tr></thead><tbody id="region-body">')
h=h.replace(".bleu.toFixed(2)+'</td></tr>'", ".bleu.toFixed(2)+'</td><td>'+semanticScores[split].per_region[regionKeys[r[0]]].mean.toFixed(4)+'</td></tr>'")
h=h.replace("let track='classification';",'const semanticScores='+json.dumps({s:{'mean':v['mean'],'per_region':v['per_region']} for s,v in report['splits'].items()})+";\nlet track='classification';")
h=h.replace('기존 평가 코드 · BLEU 평가 코드는 공개 업데이트 예정','기존 평가 코드 · BLEU·BLEURT 평가 코드는 공개 업데이트 예정')
p.write_text(h,encoding='utf-8')
(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
print('Updated two local pages with full BLEURT results and diagnostic limitations.')
