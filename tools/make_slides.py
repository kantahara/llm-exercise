"""課題1の発表資料と結果の表を、実行結果から作る： python tools/make_slides.py runs/team/task1_..."""
import csv, json, os, re, sys, statistics as st
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
run = sys.argv[1]; OUT = os.path.join(os.path.dirname(__file__), '..', '提出物')
R = {(r['model'], r['指標'], r['評価データ']): r for r in csv.DictReader(open(f'{run}/results.csv', encoding='utf-8-sig'))}
cfg, inp, gens = (json.load(open(f'{run}/{n}.json')) for n in ('config', 'inputs', 'generations'))
M = [('pretrain', '事前学習'), ('sft', 'SFT'), ('grpo', 'GRPO')]
sets = lambda m: list(dict.fromkeys(k[2] for k in R if k[1] == m))
def cell(m, metric, s, pct):
    r = R[m, metric, s]; v, lo, hi = (float(r[k]) for k in ('値', '下限', '上限'))
    return f'{v:.0%}（{lo:.0%}〜{hi:.0%}）' if pct else f'{v:.2f}（{lo:.2f}〜{hi:.2f}）'
def table(metric, pct):
    return [['評価データ'] + [n for _, n in M]] + [[s] + [cell(m, metric, s, pct) for m, _ in M] for s in sets(metric)]
ADD = '足し算 完全一致（指示形式）'
T = {'損失': table('損失', False), '足し算': table(ADD, True), '構文': table('構文の正しさ', True)}

# 誤答の分析
def adds(m, head):
    return [(eval(g['q'][:-1]), g['out'].strip()) for g in gens
            if g.get('style') == '指示形式' and g['model'] == m and g['set'].startswith(head)]
err = {m: [abs(int(o) - t) for t, o in adds(m, '1桁') if o != str(t) and re.fullmatch(r'-?\d+', o)] for m in ('sft', 'grpo')}
two = {m: [int(o) for _, o in adds(m, '2桁') if re.fullmatch(r'\d+', o)] for m in ('sft', 'grpo')}
facts = {m: dict(wrong=len(err[m]), within1=sum(e <= 1 for e in err[m]), within2=sum(e <= 2 for e in err[m]),
                 two_n=len(two[m]), two_in_range=sum(2 <= x <= 18 for x in two[m])) for m in err}
json.dump(facts, open(f'{run}/facts.json', 'w')); print(facts)

with open(f'{OUT}/課題1_結果の表.md', 'w') as f:
    f.write(f"# 課題1 結果の表\n\n実行: `{os.path.basename(run.rstrip('/'))}`、コミット `{cfg['git']['commit'][:7]}`。全指標は同じフォルダの `課題1_結果の表.csv`\n")
    for k, note in [('損失', '1トークンあたりの交差エントロピー。かっこ内は文書単位のブートストラップ95%区間'),
                    ('足し算', '指示形式・温度0・応答が正解の数だけのとき正答。かっこ内はWilsonの95%信頼区間'),
                    ('構文', '温度1、20プロンプト×5シードの平均。かっこ内はシード間の最小〜最大')]:
        f.write(f'\n## {k}\n\n{note}\n\n' + '\n'.join('| ' + ' | '.join(r) + ' |' + ('\n|' + '---|' * len(r) if i == 0 else '') for i, r in enumerate(T[k])) + '\n')
open(f'{OUT}/課題1_結果の表.csv', 'wb').write(open(f'{run}/results.csv', 'rb').read())

P = Presentation(); P.slide_width, P.slide_height = Inches(13.333), Inches(7.5)
DARK, TEAL = RGBColor(0x22, 0x2B, 0x36), RGBColor(0x0B, 0x7A, 0x85)
def text(s, x, y, w, h, lines, size=20, color=DARK, bold=False):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    for i, l in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = l; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, 'Hiragino Sans'
        p.space_after = Pt(size * .5)
def slide(title, lines=(), tab=None, note=None):
    s = P.slides.add_slide(P.slide_layouts[5])
    t = s.shapes.title; t.left, t.top, t.width, t.height = (Inches(v) for v in (.6, .35, 12.1, .95)); t.text = title
    p = t.text_frame.paragraphs[0]; p.alignment = 1
    p.runs[0].font.size, p.runs[0].font.bold, p.runs[0].font.color.rgb, p.runs[0].font.name = Pt(28), True, TEAL, 'Hiragino Sans'
    y = 1.5
    if tab:
        g = s.shapes.add_table(len(tab), 4, Inches(.6), Inches(y), Inches(12.1), Inches(.5 * len(tab))).table
        for j, w in enumerate((4.9, 2.4, 2.4, 2.4)): g.columns[j].width = Inches(w)
        for i, r in enumerate(tab):
            for j, v in enumerate(r):
                c = g.cell(i, j); c.text = v; f = c.text_frame.paragraphs[0].runs[0].font
                f.size, f.name, f.bold = Pt(14), 'Hiragino Sans', i == 0
                c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else RGBColor(0xFF, 0xFF, 0xFF) if i % 2 else RGBColor(0xEE, 0xF4, 0xF5)
                f.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else DARK
        y += .5 * len(tab) + .1
        text(s, .6, y, 12.1, .4, [note], 12, RGBColor(0x5A, 0x65, 0x70)); y += .55
    text(s, .6, y, 12.1, 7.2 - y, lines, 18)

s = P.slides.add_slide(P.slide_layouts[6])
text(s, .9, 2.3, 11.5, 1.2, ['LLM演習 課題1：CodeBot のモデル比較'], 36, TEAL, True)
text(s, .9, 3.6, 11.5, 1.5, ['事前学習・SFT・GRPO の3モデルを同じ条件で測る', 'ソフトウェア工学特論　班名・氏名：（記入）'], 20)
slide('測り方：3モデルに同じ入力・同じ採点を使う', [
    '損失：文書の全トークンと終了トークンの交差エントロピー（トークン平均）。TinyCodes 200件、自作コード20件、標準ライブラリの関数60件、SFTの応答200件',
    '足し算：「### Instruction: 3+4= ### Response:」の形式、温度0、最大16トークン。応答が正解の数だけのときに正答とする',
    '構文：温度1、最大200トークン、20プロンプト×5シード。ast.parse が通り、中身のある文を含み、途中で切れていないものを正しいとする',
    '空の応答や単語1つも ast.parse は通るため、不正解になるよう採点を作った',
    'テスト：採点、公式の生成との一致、損失の計算、学習データ外のデータが学習データに入っていないことを pytest で確認',
    f"環境：{cfg['env']['chip']}（{cfg['env']['device']}）、Python {cfg['env']['python']}、PyTorch {cfg['env']['torch']}、シード0"])
slide('損失：学習データ外で大きく上がり、SFTでさらに上がる', [
    '事前学習モデルでも、TinyCodes と似た長さの自作コードで損失が約5倍になる。学習データへの適合が強い',
    'SFT後はコードの損失が上がり、応答部分の損失はほぼ0になる。1,092件の会話データに合わせて重みが動き、事前学習の内容を一部忘れたと考えられる',
    'GRPO は SFT とほぼ同じ。学習率が 7e-6 と小さく、足し算だけを動かしているため'],
    T['損失'], 'かっこ内は文書単位のブートストラップ95%区間')
slide('足し算：81問の中では上がるが、範囲外は1問も解けない', [
    'GRPO は81問の正答率を上げた。ただし81問はすべて SFT と GRPO の学習に使われた問題である',
    f"2桁+2桁にも、GRPO の数字の応答{facts['grpo']['two_n']}件中{facts['grpo']['two_in_range']}件が2〜18（学習した答えの範囲）だった",
    f"誤答は正解に近い（差が1：SFT {facts['sft']['within1']}/{facts['sft']['wrong']}件、GRPO {facts['grpo']['within1']}/{facts['grpo']['wrong']}件）。1桁の範囲では、大まかな大きさは捉えている",
    '81問の正答率が示すのは「学習した問題をどれだけ再現できるか」で、足し算の手順を身につけたことの証拠にはならない'],
    T['足し算'], '指示形式・完全一致。かっこ内は Wilson の95%信頼区間')
slide('構文：SFTで指示に従うようになるが、新しい指示では下がる', [
    '事前学習モデルは指示の形式を知らず、空の応答や無関係な文字列が多い',
    'SFT後、学習した指示にはほぼ100%正しいコードを返す。新しい指示では7割前後に下がる',
    '構文が正しくても、内容は指示と合わないことが多い（例：母音を数える指示に「count = 0」だけ）',
    f"TinyCodes 自体も、この採点で正しいのは{inp['tinycodes_syntax_ok']:.0%}。続きの生成が低い一因になる"],
    T['構文'], '20プロンプト×5シードの平均。かっこ内はシード間の最小〜最大')
slide('まとめ', [
    '学習段階による違い：SFT は指示への応答を可能にし、コードの損失を悪化させた。GRPO は足し算81問だけを改善した',
    '学習データ内外の違い：損失・足し算・構文のすべてで、学習データ外の結果が悪い。足し算の差が最も大きい（GRPO：83% と 0%）',
    '81問の正答率は記憶の再現度を含む。学習していない1桁の問題を解けるかは、評価用の問題を除いて学習し直す課題2で調べる',
    '限界：自作コードは20件と少なく、構文の正しさは内容の正しさを測っていない。各段階の配布モデルは1つずつで、学習のばらつきはわからない',
    'AI（Claude Code）を、コード作成・実験の実行・資料の下書きに使用した'])
P.save(f'{OUT}/課題1_発表資料.pptx')
