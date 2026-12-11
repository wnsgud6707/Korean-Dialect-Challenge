import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from challenge_v2 import score_joint

class JointEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.answers=[dict(sample_id='a',label='jeju',standard='나는 간다')]

    def test_classification_and_text_are_independent(self):
        result=score_joint(self.answers,[dict(sample_id='a',prediction='jeju',standard_text='나는')])
        self.assertEqual(result['classification']['accuracy'],1)
        self.assertEqual(result['standardization']['cer'],.5)

    def test_duplicate_and_missing_outputs_rejected(self):
        row=dict(sample_id='a',prediction='jeju',standard_text='나는 간다')
        for predictions in ([],[row,row],[dict(row,sample_id='b')]):
            with self.assertRaises(ValueError):score_joint(self.answers,predictions)

    def test_output_cannot_add_answer_fields(self):
        with self.assertRaises(ValueError):score_joint(self.answers,[dict(sample_id='a',prediction='jeju',standard_text='나는 간다',label='jeju')])

if __name__=='__main__':unittest.main()
