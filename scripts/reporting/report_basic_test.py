from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/basic_translation_test_20261203'
assert (out/'complete.json').exists()
r=json.loads((out/'results.json').read_text('utf-8'))
names={'asr_only':'Whisper turbo 그대로','phrase_rules':'Whisper turbo + 치환 규칙','gru':'Whisper turbo + GRU Attention','transformer':'Whisper turbo + Transformer'}
lines=['# 기본 변환 모델 Test 비교 — 2026-12-03','','Validation에서 선택했던 GRU·Transformer checkpoint를 그대로 Public·Hidden Test에서 평가했다. 새 학습이나 Test를 이용한 설정 변경은 하지 않았다. 기존 방언 분류기는 변경하지 않았다.','','## 공통 조건','','- Public 3,043개, Hidden 3,058개 전체. 고정 입력·정답 파일 체크섬 및 예측 ID 일치를 확인했다.','- Whisper large-v3-turbo 고정, batch 4, 한국어 transcribe, greedy decoding, max_new_tokens 160.','- ASR 출력을 한 번 생성하고 네 방식이 공유했다. 기존 치환 규칙도 같은 전사로 다시 평가했다.','- GRU·Transformer의 선택 checkpoint와 문자 사전은 변경하지 않았다. 학습 때와 같은 greedy 문자 생성, 최대 128토큰.','- BLEU: SacreBLEU 2.6.0, corpus BLEU-4, NFC·기호 공백 치환·공백 정리, 공백 단위 어절, tokenize none, smooth exp, effective_order false.','- BLEURT: lucadiliello/BLEURT-20 PyTorch 변환 모델, 원본 정답·예측 입력의 발화별 점수 평균. 정확도나 S-Faithful 점수가 아닌 참고 의미 유사도다.','','## 결과','','| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |','|---|---:|---:|---:|---:|']
for name in names:
 a,b=r['splits']['public'][name],r['splits']['hidden'][name]
 lines.append(f"| {names[name]} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |")
lines += ['','## 이전 결과와의 관계','', '이전 baseline은 batch 1로 음성 인식한 결과였다. 이번에는 네 모델 비교의 입력 조건을 맞추기 위해 batch 4로 전사를 공유했다. FP16 배치 연산 등으로 전사가 달라질 수 있어 이전 점수와 혼용하지 않는다.']
for split in ['public','hidden']:
 n=r['splits'][split]['phrase_rules']['changed_vs_old_batch1']
 lines.append(f'- {split}: 기존 baseline과 최종 표준어 출력이 다른 발화 {n}개.')
lines+=['','기존 baseline의 예측·모델·이전 평가 파일은 보존했다. 홈페이지의 표준어 Test 리더보드는 이번 공통 조건의 결과로 갱신하며, 별도 Validation 비교 패널은 제거한다. 학습 조건 설명은 Baseline 탭에 유지한다.','','기존 latency는 batch 1의 기존 통합 baseline 측정값이다. 이번 실행 시간으로 새 모델의 단일 요청 지연을 주장하지 않으며 새 모델 latency는 측정하지 않았다.','','## 재현 자료','','- 평가 코드: `experiments/recording_v2/evaluate_basic_test.py`','- 입력·모델 고정 설정: `data/basic_translation_test_20261203/lock.json`','- 결과: `data/basic_translation_test_20261203/results.json`','- 완료 및 checkpoint 불변 확인: `data/basic_translation_test_20261203/complete.json`','- 각 분할·모델의 예측 파일은 같은 로컬 디렉토리에 보관한다. Hidden 자료와 음성·전사·정답은 공개하지 않는다.','','GitHub 업로드는 하지 않았다.']
(ROOT/'reports/basic_translation_test_2026-12-03.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({s:{k:{m:v[m] for m in ['bleu','bleurt']} for k,v in models.items()} for s,models in r['splits'].items()},indent=2))
