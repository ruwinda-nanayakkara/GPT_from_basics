import pytest
import torch
from transformer.layers import make_pad_mask, make_causal_mask
from transformer.model import Transformer

vocab_size = 50

@pytest.fixture
def model():
    torch.manual_seed(0)
    m  = Transformer(vocab_size=vocab_size, d_model=32, n_heads=4,
                     n_layers=2, d_ff=64)
    return m.eval()

def test_output_shape(model):
    src = torch.randint(3, vocab_size, (2, 7))
    tgt = torch.randint(3, vocab_size, (2, 5))
    print(src)
    print(tgt)
    assert model(src, tgt).shape == (2, 5, vocab_size)

def test_causal_masK():
    m = make_causal_mask(4)
    assert m.shape == (1,1,4,4)
    assert m.dtype == torch.bool
    assert torch.equal(m[0,0], torch.tensor([[1,0,0,0],
                                             [1,1,0,0],
                                             [1,1,1,0],
                                             [1,1,1,1]]
                                             ))
