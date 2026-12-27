"""Shared chart rendering and in-domain prompt templates."""
import json
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

PROMPTS = [
    "本图记录了各项目的件数。{note}请按最终有效数值作答。X 代表 {x}，Y 代表 {y}。分别给出 X 和 Y 的件数，以及哪个更多。",
    "请比较 {x}（X）与 {y}（Y）的件数。{note}请报告两项的最终件数和件数较多的一项。",
]
FORMAT = '只输出一个 JSON 对象，不要解释。键 x、y 的值为整数，键 larger 的值只允许为 "X" 或 "Y"。'
COLORS = ("#24648D", "#167366", "#5667A1", "#855337")
INK = "#183246"


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=fh)


@lru_cache(maxsize=None)
def font(size, bold=False):
    opts = ["arialbd.ttf" if bold else "arial.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in opts:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def draw_chart(path, data, style):
    """600*400 logical pixels, 2x. Scale, axes, order and design stay fixed on redraw."""
    im = Image.new("RGB", (1200, 800), "white")
    d = ImageDraw.Draw(im)
    def label(x, y, s, n=15, strong=False, anchor="mm", color=INK):
        d.text((x*2, y*2), str(s), font=font(n*2, strong), anchor=anchor, fill=color)
    def grid(x1, y1, x2, y2):
        d.line((x1*2, y1*2, x2*2, y2*2), fill="#D9E2EA", width=2)
    label(26, 30, "Items by project", 21, True, "lm")
    label(574, 30, "Unit: items", 14, False, "rm", "#4F6477")
    grid(26, 53, 574, 53)
    bar = COLORS[style["palette"]]
    if style["horizontal"]:
        for tick in range(0, 101, 20):
            p = 96 + 4.35*tick
            grid(p, 70, p, 350)
            label(p, 371, tick, 13, color="#526778")
        for j, (name, value) in enumerate(data.items()):
            y = 97 + 56*j
            label(83, y, name, 15, anchor="rm")
            right = 96 + 4.35*value
            d.rectangle([192, 2*y-28, right*2, 2*y+28], fill=bar)
            label(right+9, y, value, 16, True, "lm")
    else:
        for tick in range(0, 101, 20):
            p = 345 - 2.52*tick
            grid(64, p, 574, p)
            label(49, p, tick, 13, anchor="rm", color="#526778")
        for j, (name, value) in enumerate(data.items()):
            x = 115 + 102*j
            top = 345 - 2.52*value
            label(x, 370, name, 15)
            d.rectangle([2*x-52, 2*top, 2*x+52, 690], fill=bar)
            label(x, top-14, value, 16, True)
    im.save(path)


def make_prompt(q, edit, template):
    note = "无勘误，以图中数据为准。"
    if edit:
        field, value = edit
        note = f"勘误：仅将 {field} 的件数更正为 {value}，其余均以图中数据为准。"
    return PROMPTS[template].format(x=q[0], y=q[1], note=note) + FORMAT
