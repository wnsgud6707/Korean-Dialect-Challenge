import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from challenge_translation import score_translation,corpus_bleu

class TranslationMetricsTest(unittest.TestCase):
    def test_exact_and_mismatched_ids(self):
        answers=[dict(sample_id='a',label='jeju',standard='오늘 나는 집에서 밥을 먹는다')]
        prediction=[dict(sample_id='a',prediction='jeju',standard_text=answers[0]['standard'])]
        result=score_translation(answers,prediction)
        self.assertAlmostEqual(result['translation']['bleu'],100)
        self.assertIsNone(result['translation']['bleurt'])
        with self.assertRaises(ValueError):score_translation(answers,prediction*2)
        with self.assertRaises(ValueError):score_translation(answers,[dict(prediction[0],sample_id='wrong')])
    def test_published_normalization(self):
        ref=['오늘 나는 집에서 밥을 먹는다']
        self.assertAlmostEqual(corpus_bleu(ref,['오늘  나는 집에서 밥을 먹는다!']),100)
        self.assertLess(corpus_bleu(ref,['오늘 나는 학교에서 잠을 잔다']),100)

if __name__=='__main__':unittest.main()
