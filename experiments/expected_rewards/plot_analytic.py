"""第 3.4 节的三张说明图。直接计算曲线，输出可编辑 SVG 和工作稿用 PNG。"""
import argparse
from fractions import Fraction as F
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

from experiments.expected_rewards.check_analytic import phi, binomial, analytic

INK, SUB = '#163650', '#425f78'
GREEN, ORANGE, BLUE = '#00776a', '#b84e13', '#4459ad'
STYLES = [(F(1, 2), ORANGE, '10 6'), (F(1), BLUE, '3 6'), (F(3, 2), GREEN, 'none')]
B, C, LAM = 3, 2, F(3, 5)


class Figure:
    def __init__(self, height):
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{height}" '
                      f'viewBox="0 0 1160 {height}" font-family="Noto Sans CJK SC, sans-serif">',
                      '<rect width="100%" height="100%" rx="15" fill="#f1f6fa"/>']

    def box(self, x, y, w, h, color='white', radius=10):
        self.lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'fill="{color}" rx="{radius}"/>')

    def text(self, x, y, value, size=21, color=INK, weight=500, align='middle'):
        self.lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                          f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')

    def path(self, pts, col, width=1.5, dash='none'):
        points = ' '.join(f'{x:.2f},{y:.2f}' for x, y in pts)
        self.lines.append(f'<polyline points="{points}" fill="none" stroke="{col}" '
                          f'stroke-dasharray="{dash}" stroke-linecap="round" stroke-width="{width}"/>')

    def save(self, folder, name):
        svg = folder / (name+'.svg')
        svg.write_text('\n'.join(self.lines+['</svg>']), encoding='utf-8')
        subprocess.run(['inkscape', str(svg), '-w', '2320', '-o',
                        str(svg.with_suffix('.png'))], check=True)


def counts():
    fig = Figure(495)
    fig.text(580, 44, '同一组有三名投资者，给定本人投资后，人数分布怎样变？', 26, INK, 700)
    for s, color in enumerate((BLUE, GREEN)):
        left = 16+572*s
        fig.box(left, 68, 556, 348)
        fig.text(left+278, 108, ['(a)  受托人看到的全组投资人数', '(b)  焦点本人已经投资'][s], 23, color, 700)
        fig.text(left+278, 145, ['三个人各自以 1/2 的概率投资', '本人占一席，另外两人各以 1/2 的概率投资'][s], 19, SUB)
        weights = binomial(3-s, F(1, 2))
        for m, p in enumerate(([F(0)]*s)+weights):
            x = left+91+125*m
            height = float(p)*296
            if p:
                fig.box(x-38, 352-height, 76, height, color, 4)
            fig.text(x, 339-height, str(p), 23, color, 700)
            fig.text(x, 387, f'{m} 人', 20)
        fig.path([(left+31, 352), (left+525, 352)], '#91a8b8')
    fig.text(580, 464, '横轴均为全组实际投资人数。左图可能无人投资，右图至少有本人投资。', 22, INK, 500)
    return fig


def panels(title, axes, note):
    fig = Figure(572)
    fig.text(580, 41, title, 26, INK, 700)
    for k, (w, col, dash) in enumerate(STYLES):
        x0 = 300+k*222
        fig.path([(x0, 79), (x0+60, 79)], col, 4, dash)
        fig.text(x0+121, 86, f'w = {float(w):g}', 21, col, 700)
    for i, (name, ticks, fn) in enumerate(axes):
        left = 16+572*i
        fig.box(left, 109, 556, 397)
        fig.text(left+278, 151, name, 22, INK, 700)
        start, end = left+84, left+519

        def uy(value):
            return 409-226*(float(value)-ticks[0])/(ticks[-1]-ticks[0])

        for v in ticks:
            y = uy(v)
            fig.path([(start, y), (end, y)], '#96aebc' if v == 0 else '#dbe6ec')
            fig.text(start-12, y+6, f'{v:g}'.replace('-', '−'), 18, SUB, 500, 'end')
        for j in range(5):
            x = start+(end-start)*j/4
            fig.text(x, 441, f'{j/4:g}', 18, SUB)
        fig.text((start+end)/2, 480, '平均投资概率 x', 20)
        for w, col, dash in STYLES:
            pts = []
            for j in range(201):
                x = F(j, 200)
                v = fn(w, x)
                if not ticks[0] <= v <= ticks[-1]:
                    raise ValueError('曲线超出坐标轴范围')
                pts.append((start+(end-start)*float(x), uy(v)))
            fig.path(pts, col, 4, dash)
    fig.text(580, 548, note, 20, SUB)
    return fig


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    counts().save(folder, 'ch3_focal_counts')
    panels('边际产出递增时，人均产出上升，投资所需的守信概率降低', [
        ('(a)  本人投资时的人均期望产出', [.5, .8, 1.1, 1.4, 1.7], lambda w, x: phi(B, w, x)),
        ('(b)  投资期望净收益为零时的守信概率', [.5, .56, .62, .68, .74, .8],
         lambda w, x: 1/(1+LAM*phi(B, w, x)))],
        '每组三名投资者，相对生产率 λ = 0.6。右图中，守信概率高于曲线时，投资期望净收益为正。'
    ).save(folder, 'ch3_output_threshold')

    def delta(w, x, start):
        values = analytic(B, C, w, x, F(3, 5), LAM)
        return values[start]-values[start+1]

    panels('提高投资概率，对两个角色的动作收益差有什么影响？', [
        ('(a)  投资者　投资收益减不投资收益', [-.2, -.1, 0, .1, .2], lambda w, x: delta(w, x, 0)),
        ('(b)  受托人　守信收益减失信收益', [-1, -.8, -.6, -.4, -.2, 0], lambda w, x: delta(w, x, 2))],
        '每组三名投资者、两名受托人。固定 y = 0.6，λ = 0.6。横轴表示概率，曲线没有时间顺序。'
    ).save(folder, 'ch3_role_payoffs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='输出 SVG 和 PNG 的目录')
    main(parser.parse_args().out.resolve())
