"""Local corpus BLEU evaluation of frozen baseline outputs. No inference."""
import hashlib
import json
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/standardization_v1'))
from text_metrics import normalize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows = [json.loads(line) for line in path.read_text('utf-8').splitlines() if line.strip()]
    indexed = {r['sample_id']: r for r in rows}
    if len(rows) != len(indexed) or not rows:
        raise ValueError('Duplicate IDs or empty data')
    return indexed


def score(refs, hyps):
    metric = BLEU(tokenize='none', lowercase=False, smooth_method='exp', effective_order=False)
    result = metric.corpus_score(hyps, [refs])
    return dict(bleu=result.score, signature=str(metric.get_signature()),
                precisions=result.precisions, bp=result.bp,
                system_length=result.sys_len, reference_length=result.ref_len)


report = {'model': 'Whisper large-v3-turbo + frozen phrase rules',
          'normalization': 'Existing text_metrics.normalize: NFC; non-alphanumeric/non-whitespace -> space; collapse whitespace; case preserved',
          'tokenization': 'Whitespace-separated Korean eojeol; no morphological tokenizer',
          'aggregation': 'Corpus BLEU-4, not mean sentence BLEU; scale 0-100, not accuracy percent',
          'meaning_evaluation': 'Not measured by this script; S-Faithful judge not yet validated',
          'splits': {}}
for split in ('public', 'hidden'):
    base = ROOT / f'data/evaluation_joint_recording_v2_{split}'
    answer_path, pred_path = base/'private/answers.jsonl', base/'baseline_predictions.jsonl'
    receipt = json.loads((base/'private/receipt.json').read_text('utf-8'))
    assert digest(answer_path) == receipt['answers_sha256'], 'Answer key changed'
    answers, predictions = read(answer_path), read(pred_path)
    assert answers.keys() == predictions.keys(), 'Prediction IDs differ'
    ids = sorted(answers)
    assert all(isinstance(predictions[i]['standard_text'], str) and isinstance(answers[i]['standard'], str) for i in ids)
    refs = [normalize(answers[i]['standard']) for i in ids]
    hyps = [normalize(predictions[i]['standard_text']) for i in ids]
    result = dict(n=len(ids), **score(refs, hyps),
                  answers_sha256=digest(answer_path), predictions_sha256=digest(pred_path))
    result['per_region'] = {}
    for region in sorted({a['label'] for a in answers.values()}):
        indexes = [j for j, i in enumerate(ids) if answers[i]['label'] == region]
        result['per_region'][region] = dict(n=len(indexes), **score([refs[j] for j in indexes], [hyps[j] for j in indexes]))
    assert abs(score(refs, refs)['bleu'] - 100) < 1e-8, 'Identity check failed'
    report['splits'][split] = result
output = ROOT/'data/semantic_evaluation_v1/baseline_bleu_20261202.json'
output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=True, indent=2))
