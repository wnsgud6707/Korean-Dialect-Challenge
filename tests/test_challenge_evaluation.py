import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from challenge_evaluation import score_predictions, prepare


class EvaluationTests(unittest.TestCase):
    def test_reordering_does_not_change_score(self):
        answers=[dict(sample_id='a',label='gangwon'),dict(sample_id='b',label='jeju')]
        predictions=[dict(sample_id='b',prediction='jeju'),dict(sample_id='a',prediction='gangwon')]
        self.assertEqual(score_predictions(answers,predictions)['accuracy'],1)
        self.assertEqual(score_predictions(answers,predictions)['macro_f1'],.4)

    def test_missing_extra_duplicate_or_invalid_predictions_fail(self):
        answers=[dict(sample_id='a',label='gangwon')]
        correct=dict(sample_id='a',prediction='gangwon')
        for predictions in ([],[correct,correct],[dict(sample_id='b',prediction='gangwon')],
                            [dict(sample_id='a',prediction='unknown')],[dict(correct,label='gangwon')]):
            with self.subTest(predictions=predictions),self.assertRaises(ValueError):
                score_predictions(answers,predictions)

    def test_preparation_does_not_expose_region_or_source_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            audio=root/'gangwon_source.wav'
            audio.write_bytes(b'test-audio')
            rows=[dict(sample_id='original-secret-id',region='gangwon',audio_path=str(audio),
                       wav_sha256=hashlib.sha256(audio.read_bytes()).hexdigest())]
            out=root/'evaluation'
            prepare(rows,'0'*64,out,'public_test')
            text=(out/'inputs/inputs.jsonl').read_text('utf-8')
            self.assertNotIn('gangwon',text)
            self.assertNotIn('original-secret-id',text)
            self.assertEqual(set(json.loads(text)),{'sample_id','path'})
            self.assertEqual(len(list((out/'inputs/audio').glob('*.wav'))),1)
            with self.assertRaises(FileExistsError):
                prepare(rows,'0'*64,out,'public_test')
