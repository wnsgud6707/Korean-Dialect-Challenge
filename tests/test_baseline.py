import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from baseline_data import classification_metrics


class MetricsTests(unittest.TestCase):
    def test_macro_f1_includes_all_five_classes(self):
        result = classification_metrics([0, 0, 1], [0, 1, 1])
        self.assertAlmostEqual(result['macro_f1'], (2/3 + 2/3) / 5)
        self.assertAlmostEqual(result['accuracy'], 2/3)
        self.assertEqual(result['confusion_matrix'][0][1], 1)

    def test_invalid_predictions_fail(self):
        for truth, predictions in [([], []), ([0], [5]), ([0], [])]:
            with self.assertRaises(ValueError):
                classification_metrics(truth, predictions)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'training packages absent')
class FreezeTests(unittest.TestCase):
    def test_only_head_updates_and_padding_is_ignored(self):
        import baseline
        baseline.dependencies()
        import torch
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForSequenceClassification
        torch.manual_seed(42)
        model = Wav2Vec2BertForSequenceClassification(Wav2Vec2BertConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, feature_projection_input_dim=160,
            conv_depthwise_kernel_size=3, classifier_proj_size=8,
            num_labels=5, apply_spec_augment=False, layerdrop=0))
        baseline.freeze_encoder(model)
        encoder_before = {k:p.detach().clone() for k,p in model.wav2vec2_bert.named_parameters()}
        head_before = model.classifier.weight.detach().clone()
        inputs = torch.randn(2, 20, 160)
        mask = torch.ones(2, 20, dtype=torch.long)
        mask[1, 12:] = 0
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        model.train()
        model.wav2vec2_bert.eval()
        loss = model(input_features=inputs, attention_mask=mask, labels=torch.tensor([0, 1])).loss
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.wav2vec2_bert.parameters()))
        optimizer.step()
        self.assertTrue(all(torch.equal(encoder_before[k], p) for k,p in model.wav2vec2_bert.named_parameters()))
        self.assertFalse(torch.equal(head_before, model.classifier.weight))
        model.eval()
        with torch.no_grad():
            cached = model.classifier(model.projector(baseline.pooled_encoder(model, dict(input_features=inputs, attention_mask=mask))))
            torch.testing.assert_close(cached, model(input_features=inputs, attention_mask=mask).logits, atol=1e-5, rtol=1e-4)
            together = model(input_features=inputs, attention_mask=mask).logits[1]
            alone = model(input_features=inputs[1:2, :12], attention_mask=mask[1:2, :12]).logits[0]
        torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)
