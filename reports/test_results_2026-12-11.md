# Test 평가 결과 (2026-12-11)

Validation에서 checkpoint를 선택한 뒤 동일 Public 3,043개와 Hidden 3,058개로 평가했습니다. 데이터와 음성·전사·개별 예측은 포함하지 않고 집계 지표만 공개합니다.

| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |
|---|---:|---:|---:|---:|
| trends_joint_asr_st | 52.22 | 0.7024 | 54.40 | 0.7145 |
| trends_whisper_conformer | 51.80 | 0.6963 | 54.58 | 0.7120 |
| trends_audio_text | 51.71 | 0.7000 | 54.12 | 0.7108 |
| copy_transformer | 48.72 | 0.7061 | 51.60 | 0.7240 |
| continued_transformer | 48.71 | 0.7061 | 51.70 | 0.7242 |
| qwen3_lora | 48.67 | 0.7069 | 52.52 | 0.7293 |
| asr_aware_transformer | 48.64 | 0.7060 | 51.64 | 0.7244 |
| phrase_rules | 45.92 | 0.7044 | 49.32 | 0.7233 |
| asr_only | 45.79 | 0.7037 | 49.08 | 0.7221 |
| transformer | 45.79 | 0.7006 | 49.20 | 0.7195 |
| gru | 44.25 | 0.6854 | 47.17 | 0.7020 |
| conformer_direct | 29.24 | 0.4790 | 30.77 | 0.4889 |
| xlsr_direct | 27.33 | 0.4578 | 28.54 | 0.4643 |
| xlsr_ctc | 22.71 | 0.4991 | 23.94 | 0.5106 |
| conformer_ctc | 18.26 | 0.4763 | 19.23 | 0.4845 |
| trends_mel_conformer | 13.00 | 0.2837 | 13.34 | 0.2898 |
| xlsr_llm | 0.05 | 0.1097 | 0.08 | 0.1123 |

분류 Macro F1: Public 87.97%, Hidden 87.57%. Accuracy: Public 88.14%, Hidden 87.67%.

BLEURT는 참고 지표이며 의미 정확도 백분율이 아닙니다. 학습·모델 선택은 Validation을 사용했지만, 프로젝트 전체에서 동일 Test를 여러 차례 확인했으므로 완전히 새로운 최종 holdout 평가로 해석하지 않습니다. 전역 화자 독립은 보장하지 않으며 녹음 단위 분할을 사용했습니다. 최신 모델별 latency는 다시 측정하지 않았습니다.

[전체 집계 JSON](test_results_2026-12-11.json), [모델·평가 코드 안내](../docs/experiments_2026-12-11.md).
