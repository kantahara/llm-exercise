"""課題2：評価用の足し算を除いて SFT・GRPO をやり直し、SFT直後とGRPO後を比べる
使い方: python task2_grpo.py --seed 0 [--sft-iters 500 --grpo-iters 500]"""
import argparse, os, random, time
import torch, torch.nn.functional as F
from common import *


def split_problems(seed=0, n_diag=2, n_off=11):
    """81問を学習用57問・評価用24問に分ける。
    ・a+b と b+a は必ず同じ側に入れる（逆順を覚えるだけで解けるのを防ぐ）
    ・評価用の答えの値は、学習用にも必ず現れるようにする（未知の答えの問題と混ざるのを防ぐ）"""
    pairs = [(a, b) for a in range(1, 10) for b in range(a, 10)]
    diag, off = [p for p in pairs if p[0] == p[1]], [p for p in pairs if p[0] != p[1]]
    rng = random.Random(seed)
    while True:
        held = set(rng.sample(diag, n_diag) + rng.sample(off, n_off))
        if {a + b for a, b in held} <= {a + b for a, b in pairs if (a, b) not in held}:
            break
    every = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    is_held = lambda p: tuple(sorted(p)) in held
    return [p for p in every if not is_held(p)], [p for p in every if is_held(p)]


def filter_sft(data, held):
    ban = {f'{a}+{b}=' for a, b in held}
    return [x for x in data if x['instruction'].replace(' ', '') not in ban]


def sft_batch(samples, device):
    """公式と同じくプロンプト部分は損失に含めない。詰め物はバッチ内の最長（16の倍数に切り上げ）に合わせる（損失は同じで速い）"""
    width = min(256, -(-max(len(i) for i, _ in samples) // 16) * 16)
    x = torch.tensor([i + [0] * (width - len(i)) for i, _ in samples], device=device)
    y = torch.tensor([l + [-100] * (width - len(l)) for _, l in samples], device=device)
    return x, y


def epochs(items, batch_size, rng):
    while True:
        order = items[:]
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            yield order[i:i + batch_size]


def train_sft(model, tok, data, cfg, rng):
    device, samples = next(model.parameters()).device, []
    for x in data:
        p, r = tok.encode(alpaca(x['instruction'])), tok.encode(x['response'] + '<|endoftext|>')
        samples.append(((p + r)[:-1][:256], ([-100] * len(p) + r)[1:][:256]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['sft_lr'])
    model.train()
    log, it = [], epochs(samples, cfg['batch_size'], rng)
    for _ in range(cfg['sft_iters']):
        x, y = sft_batch(next(it), device)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        log.append(loss.detach())
    return torch.stack(log).tolist()


def token_probs(model, ids):
    p = F.softmax(model(ids)[:, :-1], -1)
    return p.gather(-1, ids[:, 1:, None]).squeeze(-1)


def grpo_loss(probs, old_probs, mask, adv, eps, n_samples):
    ratio, adv = probs / (old_probs + 1e-8), adv[:, None]
    obj = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv) * mask
    return -obj.sum() / n_samples


def active_rows(adv, multiple=32):
    """アドバンテージが0の行（全問正解・全問不正解のグループ）は損失も勾配も0なので計算から省く。
    行数は multiple の倍数にそろえ、足りない分は0の行で埋める"""
    order = sorted(range(len(adv)), key=lambda i: adv[i] == 0)
    n = sum(a != 0 for a in adv)
    return order[:min(len(adv), max(1, -(-n // multiple)) * multiple)]


def advantages(rewards, group_size):
    r = torch.tensor(rewards, dtype=torch.float).view(-1, group_size)
    return (r - r.mean(1, keepdim=True)).flatten()


def evaluate(model, tok, problems, samples=0):
    """温度0の完全一致。samples>0 なら温度1で各問 samples 回の平均も返す"""
    prompts = [alpaca(f'{a}+{b}=') for a, b in problems]
    outs = generate_texts(model, tok, prompts, 16, 0.0)
    res = {'n': len(problems), 'correct': sum(exact_answer(o, a + b) for (o, _), (a, b) in zip(outs, problems)),
           'correct_last_number': sum(last_number(o, a + b) for (o, _), (a, b) in zip(outs, problems)),
           'outputs': {f'{a}+{b}': o for (o, _), (a, b) in zip(outs, problems)}}
    res['greedy_acc'] = res['correct'] / res['n']
    if samples:
        outs = generate_texts(model, tok, [p for p in prompts for _ in range(samples)], 16, 1.0, batch=512)
        gts = [a + b for a, b in problems for _ in range(samples)]
        res['sampled_acc'] = sum(exact_answer(o, g) for (o, _), g in zip(outs, gts)) / len(gts)
    return res


def train_grpo(model, tok, train, held, cfg, rng):
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['grpo_lr'])
    enc = {p: tok.encode(alpaca(f'{p[0]}+{p[1]}=')) for p in train}
    t0 = time.time()
    log, it, G = [], epochs(train, cfg['batch_size'], rng), cfg['group_size']
    for i in range(cfg['grpo_iters']):
        probs = [p for p in next(it) for _ in range(G)]
        prompts = [enc[p] for p in probs]
        # 更新前の自分自身で生成するので、旧モデルの確率は更新前に計算しておけばよい（モデルの複製は不要）
        outs = generate_batch(model, prompts, tok.end_token_id, cfg['max_new_tokens'], 1.0)
        rewards = [float(last_number(tok.decode(o), a + b)) for (o, _), (a, b) in zip(outs, probs)]
        adv = advantages(rewards, G)
        keep, n_samples = active_rows(adv.tolist()), len(probs)
        adv, prompts, outs = adv[keep].to(device), [prompts[k] for k in keep], [outs[k] for k in keep]
        width = max(len(p) + len(o) for p, (o, _) in zip(prompts, outs))
        ids = torch.tensor([(p + o) + [0] * (width - len(p) - len(o)) for p, (o, _) in zip(prompts, outs)], device=device)
        mask = torch.tensor([[0.] * len(p) + [1.] * len(o) + [0.] * (width - len(p) - len(o))
                             for p, (o, _) in zip(prompts, outs)], device=device)[:, 1:]
        model.eval()
        with torch.no_grad():
            old = token_probs(model, ids)
        model.train()
        for _ in range(cfg['updates_per_generation']):
            loss = grpo_loss(token_probs(model, ids), old, mask, adv, cfg['epsilon'], n_samples)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {'iter': i + 1, 'reward': sum(rewards) / len(rewards)}
        if (i + 1) % cfg['eval_interval'] == 0:
            rec['train_acc'] = evaluate(model, tok, train)['greedy_acc']
            rec['held_acc'] = evaluate(model, tok, held)['greedy_acc']
            print(f"seed{cfg['seed']} {rec} {time.time() - t0:.0f}s", flush=True)
        log.append(rec)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sft-iters', type=int, default=500)
    ap.add_argument('--grpo-iters', type=int, default=500)
    ap.add_argument('--kind', default='task2')
    a = ap.parse_args()
    cfg = dict(seed=a.seed, split_seed=0, batch_size=32, sft_iters=a.sft_iters, sft_lr=3e-4,
               grpo_iters=a.grpo_iters, grpo_lr=7e-6, group_size=8, updates_per_generation=2, epsilon=0.2,
               max_new_tokens=16, eval_interval=25, eval_samples=32)
    run = new_run(a.kind, cfg)
    train, held = split_problems(cfg['split_seed'])
    save_json(run, 'split.json', {'train': train, 'held': held})
    set_seed(cfg['seed'])
    rng, tok = random.Random(cfg['seed']), load_tokenizer()
    model = GPT.load_from(f'{CODEBOT}/model_pretrain.pt', device=get_device())
    result, t = {}, time.time()

    def record(stage):
        nonlocal t
        sec = time.time() - t
        result[stage] = {'seconds': sec, 'train': evaluate(model, tok, train, cfg['eval_samples']),
                         'held': evaluate(model, tok, held, cfg['eval_samples'])}
        print(f"seed{a.seed} {stage}: {sec:.0f}s", {k: (round(v['greedy_acc'], 3), round(v['sampled_acc'], 3))
              for k, v in result[stage].items() if k != 'seconds'}, flush=True)
        save_json(run, 'result.json', result)
        t = time.time()

    sft_log = train_sft(model, tok, filter_sft(load_sft_data(), held), cfg, rng)
    record('sft')
    model.save(os.path.join(run, 'model_sft.pt'))
    log = train_grpo(model, tok, train, held, cfg, rng)
    record('grpo')
    model.save(os.path.join(run, 'model_grpo.pt'))
    save_json(run, 'log.json', {'sft_loss': sft_log, 'grpo': log})
    print(run)


if __name__ == '__main__':
    main()
