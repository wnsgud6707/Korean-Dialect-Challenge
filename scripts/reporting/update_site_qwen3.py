from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'data/qwen3_test_20261210'
report=json.loads((out/'results.json').read_text('utf-8'));receipt=json.loads((out/'complete.json').read_text('utf-8'))
assert hashlib.sha256((out/'results.json').read_bytes()).hexdigest()==receipt['results_sha256']
epoch=report['selection']['epoch'];name='Whisper turbo + Qwen3-8B'+(' QLoRA' if epoch else ' 학습 전')
p=ROOT/'submission/Team_박준형_202020733.html';h=p.read_text('utf-8');backup=ROOT/'scripts/reporting/site_before_qwen3_20261210.html'
if not backup.exists():backup.write_text(h,encoding='utf-8')
m=re.search(r'const testTranslationScores=(.*?);\n',h);scores=json.loads(m.group(1))
for split in ['public','hidden']:scores[split].update(report['splits'][split])
h=h[:m.start(1)]+json.dumps(scores,ensure_ascii=False)+h[m.end(1):]
if 'id="qwen3-experiment"' not in h:
    h=h.replace('const translationNames={','const translationNames={"qwen3_lora":'+json.dumps(name,ensure_ascii=False)+',')
    start=h.index('<select id="region-model">');end=h.index('</select>',start);h=h[:end]+f'<option value="qwen3_lora">{name}</option>'+h[end:]
    panel=f'''<div class="panel" id="qwen3-experiment"><h3>사전학습 언어모델로 표준어 변환</h3><p>기존 Whisper turbo 전사문을 Qwen3-8B에 입력했습니다. 음성 Adapter를 새로 붙인 이전 Qwen 실험과 달리, 이미 학습된 텍스트 언어모델을 표준어 변환기로 사용합니다.</p><p>Train 21,222개로 2 epoch, NF4 양자화와 rank 8·alpha 16 QLoRA를 사용했습니다. Thinking은 끄고 변환 문장만 출력합니다. 학습 전 모델과 각 epoch 모델을 Validation 3,120개에서 비교했습니다. 선택된 checkpoint: epoch {epoch} (0은 학습 전). Test는 선택 이후 평가했습니다.</p><p>기존과 같은 Public 3,043개·Hidden 3,058개를 BLEU와 BLEURT로 평가했습니다. 문장의 의미·부정·수량·이름을 보존하도록 지시했지만, 지시문 자체가 의미 보존을 보장하지는 않습니다. BLEURT는 참고 유사도 지표입니다.</p><a href="#/leaderboard">평가 결과 보기</a></div>'''
    start=h.index('<section class="page" id="baseline"');end=h.index('</section>',start);h=h[:end]+panel+h[end:]
h=h.replace('표준어 변환은 열여섯 가지 방식을','표준어 변환은 열일곱 가지 방식을')
p.write_text(h,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(h,encoding='utf-8');(out/'combined_leaderboard.json').write_text(json.dumps({'splits':scores},ensure_ascii=False,indent=2),encoding='utf-8')
a,b=scores['public']['qwen3_lora'],scores['hidden']['qwen3_lora']
text=f"# Qwen3-8B 표준어 변환 결과\n\nValidation으로 선택한 epoch: {epoch} (0=학습 전).\n\n| 모델 | Public BLEU | Public BLEURT | Hidden BLEU | Hidden BLEURT |\n|---|---:|---:|---:|---:|\n| {name} | {a['bleu']:.2f} | {a['bleurt']:.4f} | {b['bleu']:.2f} | {b['bleurt']:.4f} |\n\n기존 동일 ASR 입력과 Test 분할을 사용했다. Git 업로드 없음.\n"
(ROOT/'reports/qwen3_results_2026-12-10.md').write_text(text,encoding='utf-8')
print(text,flush=True)
