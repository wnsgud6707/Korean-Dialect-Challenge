from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/recording_v2'))
from train_basic_translation import bleu,normalize,read,save
from improve import edit
base=ROOT/'artifacts/basic_translation_20261202'
report=json.loads((base/'validation_comparison.json').read_text('utf-8'))
assert 'semantic_metric' in report, 'Comparison still running'
rows=read(ROOT/'data/expansion_v2/selection/validation.jsonl')
changed=[r for r in rows if normalize(r['dialect'])!=normalize(r['standard'])]
asr=read(ROOT/'data/standardization_recording_v2/asr_turbo_validation.jsonl')
hyp={'whisper_turbo_only':{r['sample_id']:r['transcript'] for r in asr},'whisper_turbo_phrase_rules':{r['sample_id']:r['standard_candidate'] for r in asr}}
for kind,d in [('gru','gru'),('transformer','transformer_uniform')]:hyp[kind]={r['sample_id']:r['standard_text'] for r in read(base/d/'validation_predictions.jsonl')}
for name,item in report['models'].items():
    item['changed_subset_n']=len(changed)
    item['changed_subset_speech_bleu']=bleu([r['standard'] for r in changed],[hyp[name][r['sample_id']] for r in changed])
rules=json.loads((ROOT/'data/standardization_recording_v2/rules.json').read_text('utf-8'))
report['gold_transcript_controls']={'copy_bleu':bleu([r['standard'] for r in rows],[r['dialect'] for r in rows]),'phrase_rules_bleu':bleu([r['standard'] for r in rows],[edit(r['dialect'],rules,2,.8) for r in rows])}
save(base/'validation_comparison.json',report)
labels={'whisper_turbo_only':'Whisper turbo 그대로','whisper_turbo_phrase_rules':'Whisper turbo + 기존 치환 규칙','gru':'Whisper turbo + GRU Attention','transformer':'Whisper turbo + 기본 Transformer'}
lines=['# 기본 표준어 변환 모델 학습 — 2026-12-02','','Train 21,222개로 기본 문자 단위 변환 모델 두 개를 처음부터 학습했다. Whisper는 고정했으며 ASR 모델을 새로 학습한 실험은 아니다. 기존 baseline과 데이터 분할은 보존했다.','','## 강의와의 연결','','- `01_1.SpeechProcessing.pdf` PDF 65쪽(슬라이드 64): Attention을 사용하는 Encoder–Decoder. GRU 기반 기본 구현의 근거.','- 같은 PDF 96쪽(슬라이드 95): Transformer Encoder–Decoder. 2층 Encoder와 2층 Decoder로 축소 구현.','- `02_ASR_SSL.pdf` PDF 55·61·62쪽: Whisper 및 Encoder–Decoder. 고정 ASR 단계의 근거.','- 강의 구조를 바탕으로 만든 비교 실험이며 특정 논문의 수치 재현을 주장하지 않는다.','','## Validation 결과','','동일한 3,120개, 동일한 Whisper turbo 전사 캐시를 사용했다. 10 epoch 중 실제 ASR 입력 Validation BLEU가 가장 높은 checkpoint를 선택했다. 아래는 모델 선택에 쓴 Validation 결과이며 Test 성능이 아니다.','','| 파이프라인 | BLEU ↑ | BLEURT ↑ | 방언·표준어가 다른 부분집합 BLEU ↑ |','|---|---:|---:|---:|']
for name,item in report['models'].items():lines.append(f"| {labels[name]} | {item['speech_bleu']:.2f} | {item['bleurt_mean']:.4f} | {item['changed_subset_speech_bleu']:.2f} |")
lines += ['',f'부분집합은 정규화된 방언·표준어가 다른 {len(changed)}개다. BLEU는 백분율 정확도가 아니며 BLEURT도 의미 정확도가 아니다. BLEURT는 PyTorch 변환 구현의 참고 점수다.','','## 실제 학습 설정','','- GRU: 양방향 1층 Encoder, 단방향 1층 Decoder, dot-product Attention, hidden 192, 약 130만 파라미터.','- Transformer: Encoder/Decoder 각 2층, hidden 192, head 4, FFN 768, 약 268만 파라미터.','- Train에서만 문자 사전 구성. 사전학습 텍스트 가중치, 외부 학습 데이터, 검색, 어댑터는 사용하지 않았다.','- Seed 42, batch 128, AdamW, gradient clipping 1, dropout 0.1, 10 epoch. GRU 학습률 0.001, Transformer 0.0003.','- Greedy decoding, 출력 최대 128문자 토큰. 학습 데이터 입력을 자르지 않았다.','- 같은 녹음이 Train/Validation에 걸치지 않는지 검사했다. padding과 미래 토큰 마스킹, 긴 ASR 입력의 동작을 확인했다.','- GPU 학습은 GRU 약 71초, 최종 Transformer 약 145초(Validation 평가 포함). 음성 모델 학습 시간이 아니라 작은 텍스트 변환 모델의 시간이다.','','## 정답 전사문을 입력했을 때','','ASR 오류가 없는 조건의 진단이며 실제 음성 입력 점수와 섞어 비교하면 안 된다.']
for name in ('gru','transformer'):lines.append(f"- {name}: {report['models'][name]['gold_transcript_bleu']:.2f} BLEU")
lines += [f"- 변환 없이 복사: {report['gold_transcript_controls']['copy_bleu']:.2f} BLEU",f"- 기존 치환 규칙: {report['gold_transcript_controls']['phrase_rules_bleu']:.2f} BLEU",'', '새 모델은 이 실험에서 기존 baseline을 넘지 못했다. 정답 전사만 입력해도 복사 점수가 높으므로 높은 전체 점수만으로 방언 변환을 잘한다고 주장하지 않는다. 기존 baseline은 그대로 유지한다.','','## 기록 및 재실행','','학습 코드: `experiments/recording_v2/train_basic_translation.py`. 비교 코드: `experiments/recording_v2/compare_basic_translation.py`. 의존성: `requirements-basic-translation.txt`. 이 코드는 현재 로컬의 고정된 recording-v2 자료와 ASR 캐시를 사용하는 실험용이며 참가자 배포용 변환은 아직 하지 않았다.','','```powershell','python experiments/recording_v2/train_basic_translation.py --model gru --epochs 10 --run-suffix _new','python experiments/recording_v2/train_basic_translation.py --model transformer --epochs 10 --run-suffix _new','```','','각 실행 디렉토리에 설정·학습 이력·best/last checkpoint·Validation 예측을 저장한다. 기존 경로를 덮어쓰지 않는다. 비교 스크립트의 `runs`는 이번 실행 디렉토리를 가리키므로 새 실행을 비교할 때 변경해야 한다.','','Transformer의 첫 실행은 긴 ASR 입력의 위치 버퍼 크기 오류로 종료되었고 보존했다. 버퍼를 늘린 실행은 초기 임베딩 크기 때문에 학습이 약했다(최고 Validation BLEU 0.98). 기본적인 작은 uniform 임베딩 초기화를 적용해 최종 실행을 완료했다. 이는 Validation에서 확인한 구현 설정 변경이며 Test는 열지 않았다.','','홈페이지·GitHub에는 이번 비교 결과를 반영하지 않았다.']
(ROOT/'reports/basic_translation_2026-12-02.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({k:{key:v[key] for key in ['speech_bleu','bleurt_mean','changed_subset_speech_bleu']} for k,v in report['models'].items()},ensure_ascii=False,indent=2))
