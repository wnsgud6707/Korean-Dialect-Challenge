"""Add measured Validation comparisons to local single-file pages only."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
report=json.loads((ROOT/'artifacts/basic_translation_20261202/validation_comparison.json').read_text('utf-8'))
assert report['split']=='validation' and report['n']==3120 and not report['test_used']
path=ROOT/'submission/Team_박준형_202020733.html'
html=path.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_basic_models_20261202.html'
if not backup.exists():backup.write_text(html,encoding='utf-8')
assert 'id="basic-model-comparison"' not in html
models=report['models']
labels={'whisper_turbo_only':'Whisper turbo 그대로','whisper_turbo_phrase_rules':'Whisper turbo + 치환 규칙 · 기존 baseline','gru':'Whisper turbo + GRU Attention','transformer':'Whisper turbo + Transformer'}
rows=''.join(f'<tr><td>{labels[k]}</td><td>{v["speech_bleu"]:.2f}</td><td>{v["bleurt_mean"]:.4f}</td></tr>' for k,v in models.items())
subset=''.join(f'<tr><td>{labels[k]}</td><td>{v["changed_subset_speech_bleu"]:.2f}</td></tr>' for k,v in models.items())
gold=report['gold_transcript_controls']
panel=f'''<div class="panel" id="basic-model-comparison"><h3>기본 변환 모델 비교 · Validation</h3><p>같은 Whisper turbo 전사 결과를 입력하고, 표준어로 바꾸는 단계만 달리했습니다. Validation 3,120개 전체를 평가한 결과입니다. 평가일: 2026.12.02.</p><div class="tablewrap"><table><thead><tr><th>표준어 변환 파이프라인</th><th>BLEU ↑</th><th>BLEURT ↑ · 참고</th></tr></thead><tbody>{rows}</tbody></table></div><div class="note">이번 비교에서는 기존 치환 규칙이 가장 높았습니다. GRU와 Transformer는 비교 모델로 남기고 기존 baseline을 유지합니다. 이 표는 모델 선택에 사용한 Validation 결과이며, 위 Public·Hidden Test 순위와 직접 비교하지 않습니다. 새 두 모델의 Test 평가는 아직 하지 않았습니다.</div><details><summary>방언 표현을 바꿔야 하는 문장만 비교하면?</summary><p>정규화 후 방언 원문과 표준어 정답이 다른 {models['gru']['changed_subset_n']:,}개를 따로 평가했습니다. 나머지 문장에는 원문을 유지하는 것만으로도 좋은 점수를 받을 수 있어 함께 확인합니다.</p><div class="tablewrap"><table><thead><tr><th>파이프라인</th><th>부분집합 BLEU ↑</th></tr></thead><tbody>{subset}</tbody></table></div></details><details><summary>음성 인식 오류가 없는 조건에서는?</summary><p>아래는 Whisper 출력 대신 정답 방언 전사문을 넣은 진단 결과입니다. 실제 음성 입력의 성능으로 해석하면 안 됩니다.</p><div class="tablewrap"><table><thead><tr><th>텍스트 처리 방식</th><th>BLEU ↑</th></tr></thead><tbody><tr><td>원문 그대로</td><td>{gold['copy_bleu']:.2f}</td></tr><tr><td>기존 치환 규칙</td><td>{gold['phrase_rules_bleu']:.2f}</td></tr><tr><td>GRU Attention</td><td>{models['gru']['gold_transcript_bleu']:.2f}</td></tr><tr><td>Transformer</td><td>{models['transformer']['gold_transcript_bleu']:.2f}</td></tr></tbody></table></div></details><p class="small">BLEU와 BLEURT는 정확도(%)가 아닙니다. BLEURT는 의미 유사도를 참고하는 보조 지표이며 순위 점수에 합산하지 않습니다.</p><a href="#/baseline">모델 구조와 학습 조건 보기</a></div>'''
start=html.index('<section class="page" id="leaderboard"')
end=html.index('</section>',start)
html=html[:end]+panel+html[end:]
panel='''<div class="panel" id="basic-model-training"><h3>직접 학습한 기본 변환 모델</h3><p>강의에서 다룬 Encoder–Decoder 구조를 바탕으로, 방언 문장을 표준어 문장으로 바꾸는 작은 모델 두 개를 학습했습니다. 두 모델 모두 Train의 문장 쌍으로 처음부터 학습했으며, 음성 인식 단계의 Whisper 가중치는 고정했습니다.</p><div class="tablewrap"><table><thead><tr><th>모델</th><th>구조</th><th>파라미터 수</th></tr></thead><tbody><tr><td>GRU + Attention</td><td>양방향 GRU Encoder 1층 · GRU Decoder 1층 · dot-product Attention</td><td>약 130만</td></tr><tr><td>기본 Transformer</td><td>Encoder 2층 · Decoder 2층 · hidden 192 · attention head 4</td><td>약 268만</td></tr></tbody></table></div><h4>학습 조건</h4><p>Train 21,222개, Validation 3,120개를 사용했습니다. 문자 사전은 Train에서만 만들었고, Seed 42 · batch size 128 · AdamW · dropout 0.1로 각각 10 epoch 학습했습니다. 학습률은 GRU 0.001, Transformer 0.0003입니다. 추가 데이터나 사전학습된 텍스트 모델은 사용하지 않았습니다.</p><p>학습 입력은 방언 전사문, 목표는 표준어 정답입니다. 모델 선택 시에는 실제 Whisper 전사 결과를 입력하고 Validation BLEU가 가장 높은 checkpoint를 골랐습니다. 추론은 greedy decoding으로 최대 128개 문자 토큰을 생성합니다. Test는 학습이나 모델 선택에 사용하지 않았습니다.</p><details><summary>학습 시간과 구현 확인</summary><p>RTX 4070에서 GRU는 약 71초, 최종 Transformer 실행은 약 145초가 걸렸습니다. Validation 평가를 포함한 실행 시간이며, 작은 텍스트 변환 모델의 학습 시간입니다. Whisper 학습 시간이나 음성 한 건의 처리 지연을 뜻하지 않습니다.</p><p>padding, 미래 토큰 마스킹, 긴 ASR 입력의 처리를 확인했습니다. Transformer는 긴 입력의 위치 정보 처리와 임베딩 초기화를 확인한 뒤 최종 실행을 완료했습니다. 기존 모델과 이전 실행 기록은 별도로 보존했습니다.</p></details><p class="small">강의 참고: 「01_1.SpeechProcessing」 슬라이드 64의 Attention 기반 Encoder–Decoder, 슬라이드 95의 Transformer. 「02_ASR_SSL」의 Whisper 구조. 강의 내용을 바탕으로 만든 기본 비교 모델이며 특정 논문의 성능을 재현한 결과는 아닙니다.</p><a href="#/leaderboard">Validation 비교 결과 보기</a></div>'''
start=html.index('<section class="page" id="baseline"')
end=html.index('</section>',start)
html=html[:end]+panel+html[end:]
html=html.replace('현재 표에는 baseline 결과만 있습니다. 참가자 결과는 채점 후 반영하며, 방언 분류와 표준어 변환의 순위는 따로 매깁니다.','위 Test 표에는 기존 baseline 결과만 있습니다. 새 변환 모델의 Validation 비교는 이 페이지 아래에 따로 표시합니다. 참가자 결과는 채점 후 반영하며, 방언 분류와 표준어 변환의 순위는 따로 매깁니다.')
resource='''<div class="resource"><div><b>기본 변환 모델 실험 · 2026.12.02</b><p>GRU Attention · Transformer 학습 조건과 Validation 비교. 새 학습 코드와 보고서는 GitHub 공개 업데이트 전입니다.</p></div><a href="#/baseline">학습 내용 보기</a></div>'''
start=html.index('<section class="page" id="resources"')
position=html.index('<h3>프로젝트 자료</h3>',start)+len('<h3>프로젝트 자료</h3>')
html=html[:position]+resource+html[position:]
path.write_text(html,encoding='utf-8')
(ROOT/'site/dist/index.html').write_text(html,encoding='utf-8')
print('Updated local baseline, leaderboard and resources sections.')
