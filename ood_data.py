"""学習データ外の評価データ（この課題のために新しく書いたもの）。未収録であることは tests で確認する"""

# TinyCodes と同じくらいの長さ・難しさの短いコード
SNIPPETS = [
"plant_heights = [12.5, 30.1, 8.4]\ntallest = max(plant_heights)\nprint(f'Tallest plant: {tallest} cm')",
"def fence_posts(length, gap):\n    return length // gap + 1\nprint(fence_posts(120, 8))",
"def rotate_left(row, k):\n    k = k % len(row)\n    return row[k:] + row[:k]\nprint(rotate_left([4, 8, 15, 16], 2))",
"tide_levels = {'dawn': 1.2, 'noon': 2.8, 'dusk': 1.9}\nfor moment, level in tide_levels.items():\n    print(moment, level)",
"def count_changes(signal):\n    changes = 0\n    for a, b in zip(signal, signal[1:]):\n        if a != b:\n            changes += 1\n    return changes",
"class Lantern:\n    def __init__(self, oil):\n        self.oil = oil\n    def burn(self, hours):\n        self.oil = max(0, self.oil - hours)\n        return self.oil",
"def ladder_reach(ladder, base):\n    return (ladder ** 2 - base ** 2) ** 0.5\nprint(round(ladder_reach(5, 3), 1))",
"bus_stops = ['harbor', 'museum', 'stadium']\nfor number, stop in enumerate(bus_stops, start=1):\n    print(f'Stop {number}: {stop}')",
"def collatz_steps(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps",
"def run_lengths(text):\n    result = []\n    for ch in text:\n        if result and result[-1][0] == ch:\n            result[-1][1] += 1\n        else:\n            result.append([ch, 1])\n    return result",
"seat_map = [[0] * 4 for _ in range(3)]\nseat_map[1][2] = 1\nfree = sum(row.count(0) for row in seat_map)\nprint(free)",
"def clamp_volume(value):\n    if value < 0:\n        return 0\n    if value > 11:\n        return 11\n    return value",
"def alternate_case(phrase):\n    out = ''\n    for i, ch in enumerate(phrase):\n        out += ch.upper() if i % 2 == 0 else ch.lower()\n    return out",
"parcel_weights = [3, 9, 4, 7]\nheavy = [w for w in parcel_weights if w > 5]\nprint('Heavy parcels:', len(heavy))",
"def digital_root(n):\n    while n >= 10:\n        n = sum(int(d) for d in str(n))\n    return n\nprint(digital_root(9875))",
"class TicketQueue:\n    def __init__(self):\n        self.waiting = []\n    def join(self, person):\n        self.waiting.append(person)\n    def serve(self):\n        return self.waiting.pop(0) if self.waiting else None",
"def split_bill(total, people, tip=0.1):\n    return round(total * (1 + tip) / people, 2)\nprint(split_bill(84.0, 3))",
"def diagonal_sum(grid):\n    return sum(grid[i][i] for i in range(len(grid)))\nprint(diagonal_sum([[1, 2], [3, 4]]))",
"raw_depth = '12.7m'\ntry:\n    depth = float(raw_depth.rstrip('m'))\nexcept ValueError:\n    depth = None\nprint(depth)",
"def merge_logs(first, second):\n    merged = sorted(first + second, key=lambda entry: entry[0])\n    return merged\nprint(merge_logs([(1, 'a')], [(0, 'b')]))",
]

# SFTデータにない、コードを求める指示
INSTRUCTIONS = [
"count vowels in a sentence and print the total", "create a function that converts minutes to hours",
"write a loop that prints every third number up to 30", "create a class for a bicycle with a gear",
"find the shortest word in a list", "create a dictionary of three planets and their moons",
"write a function that swaps the first and last element", "print a triangle of stars with five rows",
"compute the average rainfall from a list", "write a function that checks if a year is a leap year in one line",
"remove all negative numbers from a list of temperatures", "create a function that repeats a word n times",
"print the multiplication table of 7 using a loop", "write a function that returns the middle element",
"create a class for a coffee machine", "count how many words start with a capital letter",
"write a function to compute the perimeter of a rectangle", "convert a list of prices to strings with a dollar sign",
"write a while loop that halves a number until it is below 1", "create a function that joins names with a dash",
]

# 標準ライブラリのトップレベル関数（書き方が TinyCodes と大きく違うコード）
STDLIB_MODULES = ['bisect', 'calendar', 'colorsys', 'fnmatch', 'heapq', 'shutil', 'statistics', 'textwrap']


def stdlib_functions(tok, max_tokens=255, min_tokens=30):
    import ast, importlib
    out = []
    for name in STDLIB_MODULES:
        with open(importlib.import_module(name).__file__) as f:
            src = f.read()
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef):
                code = '\n' + ast.get_source_segment(src, node) + '\n'
                if min_tokens <= len(tok.encode(code)) <= max_tokens:
                    out.append(code)
    return out
