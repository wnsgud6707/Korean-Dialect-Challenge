from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'data/translation_trends_test_20261209'
receipt=json.loads((out/'complete.json').read_text('utf-8'));report=json.loads((out/'results.json').read_text('utf-8'))
assert receipt['checkpoints_unchanged'] and receipt['results_sha256']==hashlib.sha256((out/'results.json').read_bytes()).hexdigest()
names={'trends_mel_conformer':'Log-Mel + Conformer','trends_whisper_conformer':'Whisper Encoder + Conformer','trends_joint_asr_st':'Whisper + Conformer·전사/번역 공동 학습','trends_audio_text':'Whisper + Conformer·음성/텍스트 번역'}
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8');backup=ROOT/'scripts/reporting/site_before_translation_trends_20261209.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
m=re.search(r'const testTranslationScores=(.*?);\n',h);scores=json.loads(m.group(1))
for split in ['public','hidden']:
    assert set(report['splits'][split])==set(names);scores[split].update(report['splits'][split])
h=h[:m.start(1)]+json.dumps(scores,ensure_ascii=False)+h[m.end(1):]
if 'id="translation-trends"' not in h:
    h=h.replace('const translationNames={','const translationNames={'+','.join(json.dumps(k)+':'+json.dumps(v,ensure_ascii=False) for k,v in names.items())+',')
    start=h.index('<select id="region-model">');end=h.index('</select>',start)
    h=h[:end]+''.join(f'<option value="{k}">{v}</option>' for k,v in names.items())+h[end:]
    panel='''<div class="panel" id="translation-trends"><h3>음성 번역 학습 방법 비교</h3><p>Log-Mel에서 Conformer를 처음부터 학습한 모델, 고정 Whisper Encoder에 Conformer를 연결한 모델, 전사와 번역을 공동 학습한 모델, 음성과 전사문을 함께 입력한 모델을 비교했습니다. 네 모델 모두 XLS-R을 사용하지 않습니다.</p><p>Log-Mel 모델은 학습된 음성 Encoder 없이 시작합니다. Whisper 계열 세 모델은 large-v3-turbo Encoder의 고정 특징을 사용하며, 기존 Whisper 전사 뒤의 텍스트 후처리 모델과는 구조가 다릅니다. Conformer 4층·차원 192·합성곱 kernel 15와 Transformer Decoder 2층을 학습했습니다. 위치 인코딩은 절대 위치, 합성곱 정규화는 프레임별 LayerNorm을 사용한 응용 구현입니다.</p><p>공동 학습은 표준어 생성 loss에 방언 전사 CTC loss를 0.3 가중치로 추가했습니다. 음성/텍스트 모델은 실제 Whisper 전사문을 입력하고, Train에서 30% 확률로 전사문 전체를 제외하거나 남은 전사문의 일반 문자 토큰을 15% 확률로 가려 음성도 활용하도록 학습했습니다. 평가에서는 정답 전사문을 입력하지 않습니다.</p><p>동일한 Train 21,222개로 각각 16 epoch 학습하고 Validation 3,120개의 BLEU로 선택했습니다. Public 3,043개와 Hidden 3,058개 전체를 평가했습니다. Test를 보고 checkpoint를 선택하지 않았습니다.</p><p>강의의 다중 과제 학습과 음성·텍스트 정렬, <a href="https://aclanthology.org/2025.emnlp-main.148/" target="_blank" rel="noopener noreferrer">Whisper-UT의 음성·텍스트 번역</a>에서 착안했습니다. 원 논문이나 MinMo·Hibiki·메아리를 재현한 모델은 아닙니다. 전사문 masking은 오류 의존도를 줄이려는 응용이며 Transcription-free Shadowing의 재현을 뜻하지 않습니다.</p><a href="#/leaderboard">Test 결과 확인</a></div>'''
    start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start);h=h[:end]+panel+h[end:]
h=h.replace('표준어 변환은 열두 가지 방식을','표준어 변환은 열여섯 가지 방식을')
h=h.replace('Whisper 기반 모델은 같은 전사 캐시를 공유하고, XLS-R 기반 모델은 음성을 직접 입력받습니다.','텍스트 후처리 방식은 같은 Whisper 전사 캐시를 공유합니다. 음성 직접 처리 방식은 각 Encoder의 음성 특징을, 음성/텍스트 방식은 음성 특징과 전사문을 함께 사용합니다.')
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8')
(out/'combined_leaderboard.json').write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 번역 방법 비교 결과 — 2026-12-09','','| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |','|---|---:|---:|---:|---:|']
for key,name in names.items():
    a,b=scores['public'][key],scores['hidden'][key];lines.append(f"| {name} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |")
(ROOT/'reports/translation_trends_results_2026-12-09.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Updated local site; no upload.')
