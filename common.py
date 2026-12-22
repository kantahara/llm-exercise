"""課題1・2で共通に使う生成・採点・記録の関数"""
import ast, hashlib, json, math, os, platform, random, re, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import get_device

CODEBOT = os.path.join(ROOT, 'codebot')
OFFICIAL_COMMIT = 'c9b6e2ed531b08dd9f451a091a34e9645148e2e2'  # oreilly-japan/deep-learning-from-scratch-6


def load_tokenizer():
    return BPETokenizer.load_from(os.path.join(CODEBOT, 'merge_rules.pkl'))


def load_sft_data():
    with open(os.path.join(CODEBOT, 'tiny_codes_sft.json')) as f:
        return json.load(f)


def alpaca(instruction):
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def forward_cached(model, ids, pos, cache):
    """KVキャッシュつきの順伝播。ids, pos は (行数, 今回のトークン数)。位置番号 = キャッシュの格納位置とし、
    自分より後ろの位置（未使用や詰め物）はマスクする。計算内容は codebot/model.py の forward と同じ。"""
    x = model.embed(ids) + model.pos_embed(pos)
    B, C, _ = x.shape
    slots = torch.arange(cache[0][0].size(2), device=ids.device)
    mask = (slots > pos[:, :, None])[:, None]                          # (B, 1, C, L)
    for block, (K, V) in zip(model.blocks, cache):
        at, h = block.attn, block.norm1(x)
        q, k, v = (W(h).view(B, C, at.n_head, at.head_dim).transpose(1, 2) for W in (at.W_q, at.W_k, at.W_v))
        idx = pos[:, None, :, None].expand_as(k)
        K.scatter_(2, idx, k); V.scatter_(2, idx, v)
        w = (q @ K.transpose(-2, -1) / at.head_dim ** 0.5).masked_fill(mask, float('-inf')).softmax(-1)
        x = x + at.W_o((w @ V).transpose(1, 2).reshape(B, C, -1))
        x = x + block.ffn(block.norm2(x))
    return model.norm(x)


@torch.no_grad()
def generate_batch(model, prompt_ids, end_id, max_new_tokens, temperature):
    """複数プロンプトをまとめて生成。戻り値は (応答トークン列, 終了トークンで止まったか) のリスト。
    公式の generate（1件ずつ、キャッシュなし）と温度0で一致することを tests で確認している。"""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n, longest = len(prompt_ids), max(map(len, prompt_ids))
    L = longest + max_new_tokens
    assert L <= model.max_context_len
    ids = torch.tensor([p + [0] * (longest - len(p)) for p in prompt_ids], device=device)
    pos = torch.tensor([len(p) for p in prompt_ids], device=device)[:, None]
    at = model.blocks[0].attn
    cache = [tuple(torch.zeros(n, at.n_head, L, at.head_dim, device=device) for _ in 'kv') for _ in model.blocks]
    h = forward_cached(model, ids, torch.arange(longest, device=device).expand(n, -1), cache)
    h = h.gather(1, (pos - 1)[:, :, None].expand(-1, -1, h.size(-1)))   # 各行の最後のトークン
    out, done = [], torch.zeros(n, 1, dtype=torch.bool, device=device)
    for step in range(max_new_tokens):
        logits = model.unembed(h[:, 0])
        nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else \
            torch.multinomial(F.softmax(logits / temperature, -1), 1)
        nxt = torch.where(done, end_id, nxt)       # 終了した行は以後ずっと終了トークン
        done = nxt == end_id
        out.append(nxt)
        if step + 1 == max_new_tokens or (step % 4 == 3 and done.all()):
            break
        h = forward_cached(model, nxt, pos, cache)
        pos = pos + 1
    model.train(was_training)
    res = []
    for r in torch.cat(out, 1).tolist():
        res.append((r[:r.index(end_id)], True) if end_id in r else (r, False))
    return res


def generate_texts(model, tok, prompts, max_new_tokens, temperature, batch=128):
    enc = [tok.encode(p) for p in prompts]
    out = []
    for i in range(0, len(enc), batch):
        out += [(tok.decode(r), d) for r, d in
                generate_batch(model, enc[i:i + batch], tok.end_token_id, max_new_tokens, temperature)]
    return out


# ---- 採点 ----
def last_number(response, gt):
    """公式の報酬と同じ採点：応答中の最後の整数が正解と一致"""
    m = re.findall(r'-?\d+', response)
    return bool(m) and int(m[-1]) == gt


def exact_answer(response, gt):
    """厳密な採点：応答が正解の数だけ（前後の空白は無視）"""
    return response.strip() == str(gt)


def valid_code(text):
    """構文が正しく、かつ中身のあるPythonコードか。
    空文字や単語1つ、文字列だけの応答も ast.parse は通るので、それらは不正解にする。"""
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return any(not (isinstance(s, ast.Expr) and isinstance(s.value, (ast.Name, ast.Constant, ast.Tuple)))
               for s in body)


def wilson(k, n, z=1.96):
    """正答率の95%信頼区間（Wilson）"""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


# ---- 記録 ----
def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_state():
    def g(*a):
        return subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True).stdout.strip()
    return {'commit': g('rev-parse', 'HEAD'),
            'dirty_code': bool(g('status', '--porcelain', '--', '*.py', 'codebot'))}


def new_run(kind, config):
    """runs/<班>/<種類>_<日時>[_seedN]/ を作り、設定・コミット・実行環境を保存する"""
    name = f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}" + (f"_seed{config['seed']}" if 'seed' in config else '')
    path = os.path.join(ROOT, 'runs', os.environ.get('TEAM', 'team'), name)
    os.makedirs(path)
    chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() \
        if platform.system() == 'Darwin' else platform.processor()
    save_json(path, 'config.json', {
        'config': config, 'git': git_state(), 'official_repo_commit': OFFICIAL_COMMIT,
        'env': {'python': platform.python_version(), 'torch': torch.__version__,
                'os': platform.platform(), 'chip': chip, 'device': str(get_device())}})
    return path


def save_json(path, name, obj):
    with open(os.path.join(path, name), 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
