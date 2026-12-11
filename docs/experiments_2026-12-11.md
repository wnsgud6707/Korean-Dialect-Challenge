# 최신 모델과 평가 코드

2026-12-11 공개본. 데이터 다운로드·복원은 README와 `docs/participant_v2_ko.md`의 기존 절차를 사용합니다. API 키는 참가자가 로컬 환경 변수로 설정합니다. 원본 음성·전사·라벨·가중치·비공개 Test 목록과 정답은 Git에 포함하지 않습니다.

## 코드 구성

| 파일 | 역할 |
|---|---|
| scripts/baseline.py | Wav2Vec-BERT frozen encoder 분류 학습 |
| experiments/recording_v2/train_basic_translation.py | GRU Attention / Transformer 변환 |
| experiments/recording_v2/train_copy_translation.py | 치환 대신 복사·생성 및 Transformer 추가 학습 |
| experiments/recording_v2/xlsr_baselines.py | XLS-R 기반 CTC / 직접 표준어 Decoder |
| experiments/recording_v2/conformer_models.py | Conformer 구조 |
| experiments/recording_v2/translation_trends.py | Log-Mel, Whisper-Conformer, 전사·번역 공동 학습, 음성·텍스트 입력 |
| experiments/recording_v2/qwen3_standardization.py | Qwen3-8B QLoRA 변환 |
| experiments/recording_v2/xlsr_llm.py | XLS-R 음성 Adapter + Qwen 실험 |
| experiments/recording_v2/train_convergence.py | 기존 최고 checkpoint에서 Validation 기준 추가 학습 |
| experiments/recording_v2/evaluate_convergence.py | 선택한 checkpoint의 동일 Test 평가 |
| scripts/challenge_translation.py | 참가자 예측 JSONL의 BLEU/BLEURT 채점 |

## 실행 환경

기본 GPU 환경은 README의 PyTorch 2.6.0 / transformers 4.49.0을 사용하고 `pip install -r requirements-translation.txt`를 추가합니다. Qwen3는 **별도 가상환경**에 `requirements-qwen3.txt`를 설치합니다. 모델 다운로드는 `download_models.py`, `download_xlsr.py`, `download_qwen3.py`에 고정 revision으로 기록되어 있습니다. CUDA wheel은 자신의 드라이버에 맞게 설치합니다.

## 참가자 실행과 운영자 실험의 구분

`participant_v2.py export-text`는 참가자가 직접 받은 AI-Hub 라벨에서 Train/Validation 텍스트 쌍을 로컬 복원합니다. 최초 baseline 학습은 README의 `--participant` 명령을 그대로 사용합니다. 최신 연구 실험 스크립트는 공개된 구조와 실제 학습·평가 코드이며 **운영자 작업 폴더 기준**입니다. 원본·비공개 자료를 복제한 공개 패키지가 아니므로 빈 clone에서 전체 실험 큐를 바로 실행할 수는 없습니다.

최신 실험이 읽는 준비물:

- `data/expansion_v2/selection/{train,validation}.jsonl` 및 해시를 담은 `report.json`: 고정 텍스트 쌍과 녹음 ID.
- `data/benchmark_recording_v2`: 검증된 오디오 및 split manifest.
- Whisper Train/Validation 전사 캐시: `prepare_asr_train_shared.py`, `standardize.py` 참조.
- `xlsr_features.py` / `translation_features.py`로 추출한 frozen encoder 특징 캐시.
- 추가 학습은 각 초기 학습 스크립트의 `artifacts/` 최고 checkpoint를 필요로 합니다. `train_convergence.py`의 REGISTRY에 경로가 명시되어 있습니다.

참가자는 복원한 공개 Train/Validation 자료를 위 모델 구조에 연결하거나 자유롭게 다른 모델을 사용할 수 있습니다. 운영자용 Hidden Test 준비물은 참가자에게 제공하지 않습니다. 원본 ZIP 전체를 추가 학습 데이터로 사용하지 않습니다.

## 추가 학습과 평가 원칙

분류는 Validation Macro F1, 표준어 변환은 Validation BLEU로 최고 checkpoint를 선택했습니다. 초기 선택 모델에서 optimizer를 새로 만들고 추가 학습했으며, 유의한 개선 없이 8회 검증하면 종료하는 정책을 사용했습니다. 학습률은 정체 시 절반으로 낮춥니다. 일부 실험은 성능 하락/저성능으로 조기 중단했습니다. 모든 모델이 수학적으로 수렴했거나 동일 학습 예산을 사용했다고 주장하지 않습니다. copy/continued 실험도 이번 비교에서는 BLEU 선택 기준으로 통일했습니다.

운영자용 `run_convergence.py` / `finish_convergence.py`는 Windows 환경의 환경별 Python 경로와 잠금 기능을 사용합니다. 다른 환경에서는 각 Python 환경에서 개별 스크립트를 실행해야 합니다. 데이터·모델 재배포나 학습 자동 실행은 하지 않습니다.

## 최신 채점 명령

```bash
python scripts/challenge_translation.py --evaluation /path/to/organizer-evaluation --predictions predictions.jsonl --output metrics.json --bleurt --device cuda
```

입력 예측 형식은 기존처럼 `sample_id`, `prediction`, `standard_text`입니다. 누락·추가·중복 ID를 거부하고 평가 폴더 체크섬을 확인합니다. BLEU는 sacrebleu 2.6.0, 정규화 후 `tokenize=none`, `smooth=exp`, `effective_order=False`인 corpus BLEU입니다. BLEURT는 `lucadiliello/BLEURT-20`의 revision `e22b9eb071dcb939da9fff08b20a7e746c72a830`, PyTorch port 0.0.1, batch 8이며 512 tokens를 넘으면 조용히 자르지 않고 오류를 냅니다. CPU 실행은 `--device cpu`를 사용합니다. 참고 지표를 생략할 때만 `--bleurt`를 빼세요.

BLEU와 BLEURT는 다른 목표를 측정하며 번역 정확도 백분율이 아닙니다. CER/WER는 기존 진단용 결과로 유지하고 순위에 사용하지 않습니다. 기존 보고서의 날짜는 당시 실험 시점을 뜻합니다. 최신 집계 기준은 `reports/test_results_2026-12-11.json`입니다.
