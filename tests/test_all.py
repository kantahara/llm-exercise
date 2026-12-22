import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest, torch, torch.nn.functional as F
from common import *
import ood_data, task1_eval as t1, task2_grpo as t2
from codebot.utils import generate


@pytest.fixture(scope='module')
def tok(): return load_tokenizer()

@pytest.fixture(scope='module')
def model(): return GPT.load_from(f'{CODEBOT}/model_sft.pt', device='cpu')


# --- 採点 ---
def test_exact_answer():
    assert exact_answer(' 12\n', 12)
    assert not exact_answer('12 apples', 12) and not exact_answer('', 0) and not exact_answer('112', 12)

def test_last_number():
    assert last_number('3+4 is 7', 7) and last_number('-3', -3)
    assert not last_number('7 or 8', 7) and not last_number('none', 0)

def test_valid_code():
    assert valid_code('x = 1') and valid_code("print('a')") and valid_code('def f():\n    return 1')
    for bad in ['', '   ', 'hello', "'text'", '12', 'def f(:', 'How can I help?']:
        assert not valid_code(bad), bad

def test_wilson():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == pytest.approx(1)

# --- 生成 ---
def test_batch_generation_matches_official(tok, model):
    prompts = [alpaca('3+4='), alpaca('create empty list'), 'def', alpaca('Hello')]
    for p, (text, _) in zip(prompts, generate_texts(model, tok, prompts, 30, 0.0)):
        assert p + text == generate(model, tok, p, 30, 0)

# --- 損失 ---
def test_doc_losses_matches_direct(tok, model):
    seqs = [([999] + tok.encode('x = 1\n'), 1), ([999] + tok.encode('def add(a, b):\n    return a + b'), 4)]
    for (s, first), (total, n) in zip(seqs, t1.doc_losses(model, seqs)):
        with torch.no_grad():
            logits = model(torch.tensor([s[:-1]]))[0]
        assert n == len(s) - first
        assert total == pytest.approx(F.cross_entropy(logits[first - 1:], torch.tensor(s[first:]), reduction='sum').item(), rel=1e-4)

# --- 学習データ外であること ---
def test_ood_not_in_training(tok):
    with open(f'{CODEBOT}/tiny_codes.txt') as f:
        corpus = f.read()
    known = {x['instruction'].lower() for x in load_sft_data()}
    assert len(ood_data.SNIPPETS) == len(ood_data.INSTRUCTIONS) == 20
    for s in ood_data.SNIPPETS:
        assert valid_code(s) and s not in corpus and s.split('\n')[0] + '\n' not in corpus, s
    assert not known & {i.lower() for i in ood_data.INSTRUCTIONS}
    std = ood_data.stdlib_functions(tok)
    assert len(std) >= 20 and all(c.strip() not in corpus for c in std)

def test_addition_sets():
    sets = list(t1.addition_sets().values())
    assert [len(s) for s in sets] == [81, 19, 90, 200]
    assert all(not set(sets[0]) & set(s) for s in sets[1:])

# --- 課題2 ---
def test_split():
    train, held = t2.split_problems()
    assert len(train) == 57 and len(held) == 24 and not set(train) & set(held)
    assert all((b, a) in held for a, b in held)
    assert {a + b for a, b in held} <= {a + b for a, b in train}
    assert t2.split_problems() == (train, held)

def test_sft_filter():
    data, (_, held) = load_sft_data(), t2.split_problems()
    kept = t2.filter_sft(data, held)
    assert len(data) - len(kept) == 24
    assert not {f'{a}+{b}=' for a, b in held} & {x['instruction'] for x in kept}

def test_advantages():
    assert t2.advantages([1, 0, 0, 0, 1, 1, 1, 1], 4).tolist() == [.75, -.25, -.25, -.25, 0, 0, 0, 0]

def test_grpo_loss():
    old, mask, adv = torch.tensor([[.5, .5], [.5, .5]]), torch.tensor([[0., 1.], [0., 1.]]), torch.tensor([.5, -.5])
    assert t2.grpo_loss(old, old, mask, adv, .2, 2).item() == pytest.approx(0, abs=1e-6)
    up = torch.tensor([[.5, .9], [.5, .5]])          # 比1.8は1.2に切られる: -(1.2*.5 - .5)/2
    assert t2.grpo_loss(up, old, mask, adv, .2, 2).item() == pytest.approx(-.05, abs=1e-5)
    p = old.clone().requires_grad_()
    t2.grpo_loss(p, old, mask, adv, .2, 2).backward()
    assert p.grad[0, 1] < 0 < p.grad[1, 1] and p.grad[:, 0].abs().sum() == 0  # 良い応答の確率を上げ、プロンプトは無視

def test_active_rows_keep_loss_and_grad(tok, model):
    """アドバンテージ0の行を省いても、損失と勾配が全行での計算と一致する"""
    adv = torch.tensor([0., 0., 0., 0., .75, -.25, -.25, -.25])
    keep = t2.active_rows(adv.tolist(), multiple=4)
    assert sorted(keep) == [4, 5, 6, 7]
    assert len(t2.active_rows([0.] * 8, multiple=4)) == 4
    ids = torch.randint(0, 999, (8, 10), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(8, 9); mask[:, :5] = 0
    model.eval()
    res = []
    for k in (list(range(8)), keep):
        model.zero_grad()
        p = t2.token_probs(model, ids[k])
        loss = t2.grpo_loss(p, p.detach() * .95, mask[k], adv[k], .2, 8)
        loss.backward()
        res.append((loss.item(), model.blocks[0].attn.W_q.weight.grad.clone()))
    assert res[0][0] == pytest.approx(res[1][0], abs=1e-6)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-6)
