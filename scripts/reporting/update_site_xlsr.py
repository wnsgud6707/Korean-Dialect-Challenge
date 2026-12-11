from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/xlsr_tests_20261206'
check=json.loads((out/'complete.json').read_text('utf-8'))
assert check['checkpoints_unchanged'] and hashlib.sha256((out/'results.json').read_bytes()).hexdigest()==check['results_sha256']
report=json.loads((out/'results.json').read_text('utf-8'))
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8')
backup=ROOT/'scripts/reporting/site_before_xlsr_20261206.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
assert 'id="xlsr-experiments"' not in h
match=re.search(r'const testTranslationScores=(.*?);\n',h);scores=json.loads(match.group(1))
for split in ('public','hidden'):
 assert set(report['splits'][split])=={'xlsr_ctc','xlsr_direct','xlsr_llm'}
 scores[split].update(report['splits'][split])
h=h[:match.start(1)]+json.dumps(scores,ensure_ascii=False)+h[match.end(1):]
names={'xlsr_ctc':'XLS-R + CTC·치환 규칙','xlsr_direct':'XLS-R + Transformer Decoder','xlsr_llm':'XLS-R + Adapter·Qwen'}
h=h.replace('const translationNames={','const translationNames={'+','.join(json.dumps(k)+':'+json.dumps(v,ensure_ascii=False) for k,v in names.items())+',')
start=h.index('<select id="region-model">');end=h.index('</select>',start)
h=h[:end]+''.join(f'<option value="{k}">{v}</option>' for k,v in names.items())+h[end:]
h=h.replace('표준어 변환은 일곱 가지 방식을 동일한 Test와 동일한 Whisper 전사로 평가했습니다.','표준어 변환은 열 가지 방식을 동일한 Test 음성으로 평가했습니다. Whisper 기반 모델은 같은 전사 캐시를 공유하고, XLS-R 기반 모델은 음성을 직접 입력받습니다.')
h=h.replace('같은 전사를 모든 변환 방식에 입력했고','같은 전사를 Whisper 기반 변환 방식에 입력했고')
h=h.replace('추가 학습·복사 모델 평가: 2026.12.06.','추가 학습·복사 및 XLS-R 모델 평가: 2026.12.06.')
panel='''<div class="panel" id="xlsr-experiments"><h3>Whisper 없이 음성부터 비교</h3><p>공식 facebook/wav2vec2-xls-r-300m Encoder의 마지막 층 음성 특징을 사용했습니다. 이 비교에서는 Encoder를 고정하고 출력부를 학습했습니다. XLS-R 전체를 미세조정한 결과는 아닙니다.</p><div class="tablewrap"><table><thead><tr><th>모델</th><th>입력과 출력</th><th>학습한 부분</th></tr></thead><tbody><tr><td>XLS-R + CTC·치환 규칙</td><td>음성 → 방언 전사 → 표준어</td><td>2층 양방향 GRU와 CTC 출력부. 치환 규칙은 기존 Train 기반 규칙 사용</td></tr><tr><td>XLS-R + Transformer Decoder</td><td>음성 → 표준어 직접 생성</td><td>음성 투영층과 Transformer Encoder·Decoder</td></tr><tr><td>XLS-R + Adapter·Qwen</td><td>음성 특징 → 언어모델 → 표준어</td><td>Adapter 정렬 학습 후 Adapter와 Qwen의 q/v LoRA 학습</td></tr></tbody></table></div><p>Train 21,222개와 Validation 3,120개를 유지했습니다. CTC·직접 생성 모델은 각각 16 epoch, Qwen 연결 모델은 Adapter 정렬 1 epoch와 LoRA 조정 1 epoch로 학습했습니다. Validation BLEU로 checkpoint를 고른 뒤 Public·Hidden Test 전체를 평가했습니다.</p><p>Qwen2.5-1.5B-Instruct의 원래 가중치는 고정하고 rank 8·alpha 16 LoRA와 Adapter만 학습했습니다. 음성 특징을 4프레임 단위로 평균해 언어모델의 입력 길이를 줄였습니다. 세 모델 모두 Whisper 전사를 입력으로 사용하지 않습니다.</p><p class="small">강의의 자기지도 음성 표현, CTC, Encoder–Decoder, 음성·언어 모델 정렬을 응용했습니다. 참고: <a href="https://huggingface.co/facebook/wav2vec2-xls-r-300m" target="_blank" rel="noopener noreferrer">XLS-R 모델 카드</a> · <a href="https://aclanthology.org/2025.iwslt-1.28/" target="_blank" rel="noopener noreferrer">IWSLT 2025 음성 Encoder–LLM 연구</a>. 한국어 방언에 맞춘 구현이며 해당 논문의 모델·성능을 그대로 재현한 것은 아닙니다.</p><a href="#/leaderboard">Test 결과 비교하기</a></div>'''
start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start);h=h[:end]+panel+h[end:]
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
(out/'combined_leaderboard.json').write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 비-Whisper 모델 비교 — 2026-12-06','','XLS-R-300M Encoder를 고정하고 세 출력 방식을 학습했다. 원래 Encoder의 전체 미세조정 결과가 아니다. Train 21,222개, Validation 3,120개를 사용하고 모든 선택은 Validation BLEU로 수행했다. Test는 선택 후 평가했다.','','| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |','|---|---:|---:|---:|---:|']
for kind in names:
 a,b=scores['public'][kind],scores['hidden'][kind]
 lines.append(f"| {names[kind]} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |")
lines+=['','CTC는 방언 전사를 학습한 뒤 기존 Train 치환 규칙을 적용한다. 직접 생성 모델은 정답 표준어를 학습한다. Qwen 연결 모델은 음성 prefix Adapter만 정렬 학습한 뒤 q/v LoRA를 추가 학습한다. 학습 범위와 파라미터 수가 달라 구조만의 완전한 통제 실험은 아니다.','','출처: https://huggingface.co/facebook/wav2vec2-xls-r-300m 및 https://aclanthology.org/2025.iwslt-1.28/ . 원 논문의 수치 재현을 주장하지 않는다. BLEURT는 참고 의미 유사도이며 정확도나 사람의 충실도 평가가 아니다.','','기존 모델은 보존했고, 홈페이지는 로컬에서만 갱신했다. Git 업로드는 하지 않았다.']
(ROOT/'reports/xlsr_baselines_2026-12-06.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Updated local site with all three evaluated non-Whisper models.')
