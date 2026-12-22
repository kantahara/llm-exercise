"""課題1：配布モデル3つ（事前学習・SFT・GRPO）を同じ条件で評価する"""
import csv, os, random, time
import numpy as np, torch, torch.nn.functional as F
from common import *
import ood_data

CFG = dict(seed=0, models=['pretrain', 'sft', 'grpo'],
           n_loss_docs=200, max_new_tokens_add=16, temperature_add=0.0,
           max_new_tokens_code=200, temperature_code=1.0, code_seeds=[0, 1, 2, 3, 4], n_prompts=20)


def split_docs():
    with open(os.path.join(CODEBOT, 'tiny_codes.txt')) as f:
        return [d for d in f.read().split('<|endoftext|>') if d.strip()]


@torch.no_grad()
def doc_losses(model, sequences, batch=32):
    """sequences: (ids, 予測対象の開始位置)。文書ごとの (損失合計, トークン数)"""
    model.eval()
    device, res = next(model.parameters()).device, []
    for i in range(0, len(sequences), batch):
        chunk = sequences[i:i + batch]
        width = max(len(s) for s, _ in chunk) - 1
        x = torch.zeros(len(chunk), width, dtype=torch.long)
        y = torch.full((len(chunk), width), -100)
        for r, (s, first) in enumerate(chunk):
            x[r, :len(s) - 1] = torch.tensor(s[:-1])
            y[r, first - 1:len(s) - 1] = torch.tensor(s[first:])
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.transpose(1, 2), y.to(device), ignore_index=-100, reduction='none')
        res += list(zip(loss.sum(1).tolist(), (y != -100).sum(1).tolist()))
    return res


def token_mean_ci(res, seed=0, n_boot=2000):
    """トークン平均の損失と、文書単位のブートストラップ95%区間"""
    a = np.array(res)
    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    boot = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return a[:, 0].sum() / a[:, 1].sum(), *np.percentile(boot, [2.5, 97.5])


def addition_sets(seed=0):
    two = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    return {
        '1桁+1桁 81問（学習データ内）': [(a, b) for a in range(1, 10) for b in range(1, 10)],
        '0を含む1桁 19問（範囲外）': [(a, b) for a in range(10) for b in range(10) if a == 0 or b == 0],
        '10〜19+1桁 90問（範囲外）': [(a, b) for a in range(10, 20) for b in range(1, 10)],
        '2桁+2桁 200問（範囲外）': random.Random(seed).sample(two, 200),
    }


def main():
    t0 = time.time()
    set_seed(CFG['seed'])
    tok, device = load_tokenizer(), get_device()
    rng = random.Random(CFG['seed'])
    end = tok.end_token_id

    # 損失用データ：文書の前後に終了トークンを置き、文書の全トークン＋終了トークンを予測させる
    def as_doc(t): return ([end] + tok.encode(t) + [end], 1)
    docs = split_docs()
    short = [d for d in rng.sample(docs, 400) if len(tok.encode(d)) <= 254][:CFG['n_loss_docs']]
    std = [c for c in ood_data.stdlib_functions(tok, max_tokens=254)]
    sft = load_sft_data()
    sft_seq = []
    for x in rng.sample(sft, CFG['n_loss_docs']):
        p = tok.encode(alpaca(x['instruction']))
        sft_seq.append(((p + tok.encode(x['response']) + [end])[:257], len(p)))
    loss_sets = {
        'TinyCodes（学習データ内）': [as_doc(d) for d in short],
        '自作の短いコード（学習データ外）': [as_doc('\n' + s + '\n') for s in ood_data.SNIPPETS],
        '標準ライブラリの関数（学習データ外）': [as_doc(c) for c in std],
        'SFTデータの応答部分（SFTの学習データ内）': sft_seq,
    }
    # 構文用プロンプト
    n = CFG['n_prompts']
    sft_code = [x['instruction'] for x in sft if valid_code(x['response'])]
    code_sets = {
        '続き：TinyCodesの1行目（学習データ内）': [(d.strip().split('\n')[0] + '\n',) * 2 for d in rng.sample(docs, n)],
        '続き：自作コードの1行目（学習データ外）': [(s.split('\n')[0] + '\n',) * 2 for s in ood_data.SNIPPETS],
        '指示：SFTデータの指示（学習データ内）': [(alpaca(i), '') for i in rng.sample(sft_code, n)],
        '指示：新しい指示（学習データ外）': [(alpaca(i), '') for i in ood_data.INSTRUCTIONS],
    }
    add_sets = addition_sets(CFG['seed'])
    run = new_run('task1', CFG)
    save_json(run, 'inputs.json', {'n_loss_docs': {k: len(v) for k, v in loss_sets.items()},
              'code_prompts': {k: [p for p, _ in v] for k, v in code_sets.items()}, 'additions': add_sets,
              'model_sha256': {m: sha256(f'{CODEBOT}/model_{m}.pt') for m in CFG['models']},
              'tinycodes_syntax_ok': sum(valid_code(d) for d in docs) / len(docs)})

    rows, gens = [], []
    for name in CFG['models']:
        model = GPT.load_from(f'{CODEBOT}/model_{name}.pt', device=device)
        for k, seqs in loss_sets.items():
            m, lo, hi = token_mean_ci(doc_losses(model, seqs))
            rows.append([name, '損失', k, len(seqs), m, lo, hi])
        for k, probs in add_sets.items():
            for style, fmt in [('指示形式', lambda a, b: alpaca(f'{a}+{b}=')), ('そのまま', lambda a, b: f'{a}+{b}=')]:
                outs = generate_texts(model, tok, [fmt(a, b) for a, b in probs],
                                      CFG['max_new_tokens_add'], CFG['temperature_add'])
                for metric, f in [('足し算 完全一致', exact_answer), ('足し算 最後の数', last_number)]:
                    c = sum(f(o, a + b) for (o, _), (a, b) in zip(outs, probs))
                    rows.append([name, f'{metric}（{style}）', k, len(probs), c / len(probs), *wilson(c, len(probs))])
                gens += [dict(model=name, set=k, style=style, q=f'{a}+{b}=', out=o, ended=d) for (o, d), (a, b) in zip(outs, probs)]
        for k, prompts in code_sets.items():
            per_seed = []
            for s in CFG['code_seeds']:
                set_seed(s)
                outs = generate_texts(model, tok, [p for p, _ in prompts], CFG['max_new_tokens_code'], CFG['temperature_code'])
                ok = [d and valid_code(prefix + o) for (o, d), (_, prefix) in zip(outs, prompts)]
                per_seed.append(sum(ok) / len(ok))
                gens += [dict(model=name, set=k, seed=s, prompt=p, out=o, ended=d, ok=g)
                         for (p, _), (o, d), g in zip(prompts, outs, ok)]
            # 区間の欄にはシード間の最小・最大を入れる
            rows.append([name, '構文の正しさ', k, len(prompts) * len(per_seed), np.mean(per_seed), min(per_seed), max(per_seed)])
        print(name, f'{time.time() - t0:.0f}s', flush=True)
    with open(os.path.join(run, 'results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['model', '指標', '評価データ', 'n', '値', '下限', '上限'])
        w.writerows([[*r[:4], *(f'{v:.4f}' for v in r[4:])] for r in rows])
    save_json(run, 'generations.json', gens)
    print(run)


if __name__ == '__main__':
    main()
