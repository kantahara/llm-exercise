# LLM演習 課題1・2 実験コード

| 場所 | 内容 |
|---|---|
| `task1_eval.py` | 課題1：3モデルの評価 |
| `task2_grpo.py` | 課題2：評価用を除いた SFT・GRPO |
| `common.py`, `ood_data.py` | 生成・採点・記録、学習データ外の評価データ |
| `tests/` | 評価・学習コードのテスト |
| `codebot/` | 公式リポジトリ oreilly-japan/deep-learning-from-scratch-6（c9b6e2e、MIT License）のコピー |

## 再現手順
```bash
python3 -m venv ~/venvs/llm && source ~/venvs/llm/bin/activate   # iCloud同期されるフォルダの外に作る
pip install -r requirements.txt
bash codebot/download_all.sh
python -m pytest tests
export TEAM=班名
python task1_eval.py                                  # 約2.5分（Apple M4）
for s in 0 1 2; do python task2_grpo.py --seed $s; done
```

実行結果（設定・コミット・環境・出力）は `runs/<班>/<実行名>/` に保存される。
