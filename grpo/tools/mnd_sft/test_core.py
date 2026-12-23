import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from .adapters import attach, adapter_state, save
from .core import temporal_inputs, selected_logp, text_loss, check_logp


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(13, 8)
        self.transformer = nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, dropout=0, batch_first=True), 1, enable_nested_tensor=False)
        self.head = nn.Linear(8, 13)
        self.depformer = nn.Linear(8, 8)

    def forward(self, x):
        t = x.shape[1]
        return self.head(self.transformer(self.emb(x), mask=torch.triu(torch.full((t,t), float('-inf')), 1)))


class Tests(unittest.TestCase):
    def test_delay_boundary(self):
        g = torch.tensor([[[10,11,12,13,14],[20,21,22,23,24]]])
        u = torch.tensor([[[30,31,32,33,34]]])
        result = temporal_inputs(torch.full((1,3,1), 99), [0,2,1], g, u)
        self.assertEqual(result.tolist(), [[[99,10,11,12,13],[99,99,99,22,23],[99,99,31,32,33]]])

    def test_cpu_tiny_lm_replay(self):
        torch.manual_seed(4)
        model = TinyLM().eval()
        tokens = torch.randint(0,13,(1,7))
        whole = model(tokens)
        prefixes = torch.cat([model(tokens[:,:s+1])[:,-1:] for s in range(7)], 1)
        targets = torch.randint(0,13,(1,7))
        check_logp(selected_logp(whole,targets), selected_logp(prefixes,targets), 1e-5)
        with self.assertRaises(ValueError):
            check_logp(selected_logp(whole,targets), selected_logp(prefixes,targets)+1, 1e-5)

    def test_adapter_freeze_grad_save(self):
        torch.manual_seed(3)
        model = TinyLM().eval()
        x = torch.randint(0,13,(1,5))
        before = model(x).detach()
        names = attach(model, rank=2, alpha=2)
        self.assertTrue(names)
        torch.testing.assert_close(before, model(x))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        loss = text_loss(model(x), x)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        opt.step()
        self.assertFalse(torch.equal(before, model(x)))
        self.assertTrue(all(k.startswith('transformer.') for k in adapter_state(model)))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'adapter.pt'
            save(model,path,{'rank':2})
            data = torch.load(path,weights_only=True)
            self.assertEqual(set(data['adapters']),set(adapter_state(model)))


if __name__ == '__main__':
    unittest.main()
