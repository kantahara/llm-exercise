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


@torch.no_grad()
def generate_batch(model, prompt_ids, end_id, max_new_tokens, temperature):
    """複数プロンプトをまとめて生成。戻り値は (応答トークン列, 終了トークンで止まったか) のリスト。
    因果マスクのモデルなので、右パディングして各行の最終位置のロジットを読めば1件ずつの生成と同じになる。"""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    lens = torch.tensor([len(p) for p in prompt_ids], device=device)
    n, longest = len(prompt_ids), int(lens.max())
    assert longest + max_new_tokens <= model.max_context_len
    ids = torch.zeros(n, longest + max_new_tokens, dtype=torch.long, device=device)
    for r, p in enumerate(prompt_ids):
        ids[r, :len(p)] = torch.tensor(p, device=device)
    rows, start = torch.arange(n, device=device), lens.clone()
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for step in range(max_new_tokens):
        logits = model(ids[:, :longest + step])[rows, lens - 1]
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(-1)
        done = done | (nxt == end_id)
        ids[rows[~done], lens[~done]] = nxt[~done]
        lens = torch.where(done, lens, lens + 1)
        if done.all():
            break
    model.train(was_training)
    ids, start, lens, done = ids.cpu(), start.tolist(), lens.tolist(), done.tolist()
    return [(ids[r, start[r]:lens[r]].tolist(), done[r]) for r in range(n)]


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
