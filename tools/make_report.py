"""課題2のレポートを、実行結果から作る： python tools/make_report.py runs/team/task2_*"""
import json, os, re, sys, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
OUT = os.path.join(os.path.dirname(__file__), '..', '提出物')
runs = sorted(sys.argv[1:], key=lambda r: r[-1])
J = lambda r, n: json.load(open(f'{r}/{n}.json'))
D = [(J(r, 'config'), J(r, 'result'), J(r, 'log'), J(r, 'split')) for r in runs]
plt.rcParams.update({'font.family': 'Hiragino Sans', 'font.size': 11})
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, (c, res, log, _) in enumerate(D):
    for key, col, name, ls in [('train', '#0B7A85', '学習用57問', '-'), ('held', '#C2571A', '評価用24問', '--')]:
        pts = [(0, res['sft'][key]['greedy_acc'])] + [(x['iter'], x[key + '_acc']) for x in log['grpo'] if key + '_acc' in x]
        ax.plot(*zip(*[(a, b * 100) for a, b in pts]), ls, color=col, lw=1.6, alpha=.75, label=name if i == 0 else None)
ax.set(xlabel='GRPO の更新回数（0 = SFT直後）', ylabel='正答率 (%)', ylim=(-4, 104))
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.3); ax.legend(frameon=False, loc='center right')
fig.tight_layout(); fig.savefig(f'{OUT}/課題2_学習曲線.png', dpi=180)

def acc(stage, key, m): return [d[1][stage][key][m] * 100 for d in D]
def ms(v): return f'{st.mean(v):.1f} ± {st.stdev(v):.1f}'
errs = {s: [abs(int(o) - eval(q)) for d in D for q, o in d[1][s]['held']['outputs'].items() if re.fullmatch(r'\s*\d+\s*', o)] for s in ('sft', 'grpo')}
one = {s: sum(e == 1 for e in errs[s]) for s in errs}; tot = {s: len(errs[s]) for s in errs}
c0, split = D[0][0], D[0][3]; cfg = c0['config']
held_pairs = '、'.join(sorted({f'{min(p)}+{max(p)}' for p in split['held']}))

d = Document(); sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3); sec.top_margin = sec.bottom_margin = Cm(2.2)
for n in ('Normal', 'Title', 'Heading 1', 'List Bullet', 'List Number'):
    f = d.styles[n].font; f.name = 'Hiragino Sans'; rp = d.styles[n].element.get_or_add_rPr().get_or_add_rFonts()
    rp.set(qn('w:eastAsia'), 'Hiragino Sans')
    for t in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme'): rp.attrib.pop(qn('w:' + t), None)
d.styles['Normal'].font.size = Pt(10.5); d.styles['Title'].font.size = Pt(20)
H = lambda t: d.add_heading(t, 1); Para = d.add_paragraph
def B(items, style='List Bullet'):
    for i in items: Para(i, style=style)
def Tab(rows, widths):
    t = d.add_table(len(rows), len(rows[0])); t.style = 'Light Grid Accent 1'; t.autofit = False
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            t.cell(i, j).width = Cm(widths[j]); t.cell(i, j).text = str(v)
            for run in t.cell(i, j).paragraphs[0].runs: run.font.size = Pt(9.5)
    Para()
d.add_heading('課題2：GRPO の汎化の検証', 0)
Para('ソフトウェア工学特論 LLM演習　／　班名・氏名：（記入）')
H('1. 目的と仮説（実験前に記述）')
Para('配布の GRPO は、1+1〜9+9 の81問すべてを学習にも評価にも使っている。この実験では評価用の問題を除いて学習し直し、学習に使っていない問題に対して GRPO が正答率を上げるかを調べる。')
B(['仮説A：学習用の正答率は GRPO で上がる。',
   '仮説B：評価用の正答率は SFT 直後で学習用より大きく低く、GRPO 後もほとんど上がらない。報酬は学習用の問題にしか与えられないため。',
   '判定基準：3シードで評価用の変化の向きがそろい、平均の変化が1問分（約4ポイント）より大きければ「効果あり」とする。'])
Para('仮説と判定基準は、本番の実行前にコミットした「仮説.md」（仮説4・5）に記録してある。')
H('2. 実験条件')
Para(f'81問を学習用57問と評価用24問に分けた。評価用は {held_pairs} と、それぞれの逆順である。分け方の理由は次のとおり。')
B(['a+b と b+a は同じ側に入れた。片方が学習用にあると、逆順を覚えるだけで解けるため。',
   '評価用の答えの値は、学習用にも必ず現れるようにした。見たことのない答えを出せないことと、計算できないことを区別するため。',
   '評価用24問は SFT と GRPO の両方の学習データから除いた。事前学習データ（TinyCodes）に「3 + 5」のような式は出てくるが、評価用の問題の答えが書かれた箇所は、正規表現での検索では見つからなかった。'])
Tab([['項目', '設定'],
     ['開始モデル', '配布の事前学習モデル model_pretrain.pt'],
     ['SFT', f"{cfg['sft_iters']}回、バッチ{cfg['batch_size']}、学習率 {cfg['sft_lr']}、1,092件から評価用24件を除いた1,068件"],
     ['GRPO', f"{cfg['grpo_iters']}回、バッチ{cfg['batch_size']}問、グループサイズ{cfg['group_size']}、学習率 {cfg['grpo_lr']}、生成1回につき更新{cfg['updates_per_generation']}回、ε={cfg['epsilon']}、生成温度1.0"],
     ['報酬', '応答中の最後の整数が正解なら1、それ以外は0（公式と同じ）'],
     ['評価', f"主指標：温度0で応答が正解の数だけのとき正答。補助指標：温度1で各問{cfg['eval_samples']}回生成した正答率"],
     ['シード', '学習は 0, 1, 2（分割は全シード共通）']], [3, 13.2])
Para('公式コードから変えた点：応答の最大長を1000から16トークンにした。バッチの順番をエポックごとに混ぜ直した。速度のため、生成にKVキャッシュを使い、アドバンテージが0の行を計算から省いた。後の2つは元の計算と一致することをテストで確認した。')
H('3. 実行環境と再現手順')
e = c0['env']
mins = [sum(x[1][s]['seconds'] for s in ('sft', 'grpo')) / 60 for x in D]
B([f"{e['chip']}（{e['device']}）、{e['os']}、Python {e['python']}、PyTorch {e['torch']}",
   f"公式リポジトリ {c0['official_repo_commit'][:7]}、実験コード {c0['git']['commit'][:7]}（GitHub URL：記入）",
   f'所要時間：1シードあたり約{st.mean(mins):.0f}分（3シードを同時に実行）。事前の試走で時間を測り、遅かった生成処理を直してから本番を回した。'])
B(['bash codebot/download_all.sh で配布モデルを取得する。', 'pip install -r requirements.txt のあと、python -m pytest tests でテストする。',
   'python task2_grpo.py --seed 0（1、2 も同様）を実行する。設定・環境・分割・出力は runs/<班>/<実行名>/ に保存される。'], 'List Number')
Para('GPU（MPS）の計算は、シードを固定しても完全に同じ値になるとは限らない。')
H('4. 結果')
rows = [['シード', '学習用 SFT直後', '学習用 GRPO後', '評価用 SFT直後', '評価用 GRPO後']]
fr = lambda r: f"{r['correct']}/{r['n']}（{r['greedy_acc']:.0%}）"
for c, r, *_ in D: rows.append([c['config']['seed'], *(fr(r[s][k]) for k in ('train', 'held') for s in ('sft', 'grpo'))])
rows.append(['平均±標準偏差 (%)', *(ms(acc(s, k, 'greedy_acc')) for k in ('train', 'held') for s in ('sft', 'grpo'))])
rows.append(['温度1の正答率 (%)', *(ms(acc(s, k, 'sampled_acc')) for k in ('train', 'held') for s in ('sft', 'grpo'))])
Para('表1　正答率（上4行は温度0）'); Tab(rows, [3.8, 3.1, 3.1, 3.1, 3.1])
d.add_picture(f'{OUT}/課題2_学習曲線.png', width=Cm(14.5)); Para('図1　GRPO 中の正答率（温度0、線は各シード）')
B([f"学習用は3シードとも100%になった（SFT直後は平均{st.mean(acc('sft','train','greedy_acc')):.0f}%）。",
   '評価用は SFT 直後も GRPO 後も、3シードすべてで24問中0問だった。24問中0問の95%信頼区間（Wilson）は0〜14%である。',
   f"温度1でも評価用は {ms(acc('sft','held','sampled_acc'))}% から {ms(acc('grpo','held','sampled_acc'))}% へ、3シードとも下がった。",
   f"評価用の応答のうち正解との差がちょうど1のものは、SFT直後で{tot['sft']}件中{one['sft']}件、GRPO後で{tot['grpo']}件中{one['grpo']}件だった（例：7+5 に 11、6+3 に 10）。"])
H('5. 考察')
Para('判定基準に照らすと、学習に使っていない問題への GRPO の効果は認められなかった。仮説A・Bはどちらも支持された。')
B(['GRPO が強めたのは、学習用の問題に対する正しい応答である。報酬は学習用の57問にしか与えられないので、評価用の問題で正しく答える方向の信号は直接には働かない。',
   '評価用が0%で、差が1の誤答が多いのは、隣の問題の答えを返しているためと考えられる。たとえば 7+5 は学習していないが、7+4=11 は学習している。似た入力の答えを再現すると、正解から1ずれる。でたらめに答えているのではなく、近い問題から答えを借りている状態といえる。',
   '温度1の正答率が下がったのは、GRPO で応答の確率が特定の答えに集中し、偶然当たることが減ったためと考えられる。',
   '課題1で見た81問の正答率（配布 GRPO で83%）は、学習した問題での値である。今回の結果からは、これを足し算の能力と読むことはできない。評価用を分けて初めて区別できる。'])
Para('限界：評価用は24問と少なく、分割は1通りだけである。モデルが小さく（約1,100万パラメータ）、学習用の問題も57問しかないため、この結果から GRPO 一般が汎化しないとはいえない。また、SFT 直後の学習用の正答率は配布 SFT モデルの81問での値（54%）より高く、配布モデルとは学習の進み方が異なる。その原因は調べていない。')
H('6. 各自の担当'); Tab([['氏名', '担当'], ['（記入）', '（記入）'], ['（記入）', '（記入）']], [5, 11.2])
H('7. AIの利用記録')
Para('Claude Code（Claude Opus 5.6）を2026年12月22日に使用した。仮説・分割方法の案、コードとテストの作成、実験の実行、結果の集計、このレポートの下書きを AI が行った。詳細は「AI利用記録.md」に示す。')
Para('人が確認した内容：（記入）')
d.save(f'{OUT}/課題2_レポート.docx')
print(one, tot, mins, held_pairs)
