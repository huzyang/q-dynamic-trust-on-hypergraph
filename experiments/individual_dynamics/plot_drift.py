"""第 3.5 节三幅图。先运行 check_drift 核对数值，再生成 SVG 和 PNG。"""
import argparse
from math import cos, sin, atan2
from pathlib import Path

import numpy as np

from experiments.expected_rewards.plot_analytic import Figure, GREEN, BLUE, ORANGE, SUB, INK
from experiments.individual_dynamics.check_drift import tau_zero, enumerate_step
from experiments.preliminaries.check_hypergraph import example
from src.shared_learning import SharedLearning


def arrow(f, x, y, end_x, end_y, color):
    a = atan2(end_y-y, end_x-x)
    f.path([(x, y), (end_x, end_y)], color, 4)
    for d in (-.45, .45):
        f.path([(end_x-14*cos(a+d), end_y-14*sin(a+d)), (end_x, end_y)], color, 4)


def increments():
    model = SharedLearning(eta=.1, tau=1., w=1.5, r=.6)
    mean = enumerate_step(np.zeros((5, 2)), example(), model)[0][3]
    t, u = mean/.5
    fig = Figure(542)
    fig.text(580, 45, '每轮只更新一项，为什么平均变化有两个分量？', 28, INK, 700)
    fig.box(18, 70, 540, 452)
    fig.box(574, 70, 568, 452)
    fig.text(288, 114, 'C₁ 的第一轮选择', 24, INK, 700)
    for j, (name, col, value) in enumerate([('守信', BLUE, f'({t:.5f}, 0)'),
                                             ('失信', ORANGE, f'(0, {u:.5f})')]):
        y = 139+107*j
        fig.box(43, y, 490, 92, '#f1f5f9')
        fig.text(288, y+34, f'已知选择{name}  ·  概率 1/2', 21, col, 700)
        fig.text(288, y+71, '平均增量  '+value, 22)
    fig.text(288, 390, '按两种选择的概率加权', 21, SUB)
    fig.text(288, 434, f'({mean[0]:.6f}, {mean[1]:.6f})', 26, GREEN, 700)
    fig.text(288, 489, '两项可同时非零，单次更新仍沿坐标轴。', 20, SUB)
    fig.text(858, 113, '两个条件均值的中点', 24, INK, 700)
    x0, y0 = 679, 438
    # 使用相同的横纵比例，黑点是初始状态，绿色箭头指向中点。
    x1, y1 = x0+4700*t, y0-4700*u
    mx, my = (x0+x1)/2, (y0+y1)/2
    fig.path([(x0, 145), (x0, y0), (1078, y0)], '#95abba', 2)
    fig.path([(x0, y1), (x1, y0)], '#96adbe', 2, '7 6')
    arrow(fig, x0, y0, x0, y1, ORANGE)
    arrow(fig, x0, y0, x1, y0, BLUE)
    arrow(fig, x0, y0, mx, my, GREEN)
    fig.box(mx-6, my-6, 12, 12, GREEN, 6)
    fig.text(x0-13, y0+23, '0', 20)
    fig.text(x0+16, y1+6, '失信条件下的平均增量', 21, ORANGE, 600, 'start')
    fig.text(mx+18, my+4, '抽样前的平均增量', 21, GREEN, 600, 'start')
    fig.text(x1+12, y0-18, '守信条件下的平均增量', 20, BLUE, 600, 'start')
    fig.text(863, 492, '横轴为守信估值增量，纵轴为失信估值增量', 19, SUB)
    return fig


def layers():
    fig = Figure(483)
    fig.text(580, 43, '从实际更新到平均场速度，两步分别改变了什么？', 27, INK, 700)
    items = [
        ('微观随机更新', '每轮抽取动作，按各组实际结果结算', '本人动作、邻居动作都随机'),
        ('固定图 ODE', '对当前动作取条件平均，用连续曲线近似多轮变化', '保留每个邻居的个人概率和名单'),
        ('平均场 ODE', '用角色平均概率描述单组环境，代入定理 1', '保留个人 Q 值和个人动作概率')]
    for i, (name, first, second) in enumerate(items):
        y = 68 + i*143
        fig.box(22, y, 1116, 104)
        fig.text(205, y+61, name, 25, [INK, BLUE, GREEN][i], 700)
        fig.path([(377, y+17), (377, y+87)], '#dce8ed', 2)
        fig.text(415, y+43, first, 22, INK, 600, 'start')
        fig.text(415, y+80, second, 20, SUB, 500, 'start')
        if i:
            arrow(fig, 205, y-33, 205, y-6, SUB)
            fig.text(415, y-11, ['小学习率下的有限时间近似', '局部邻居概率的平均场替换'][i-1],
                     19, ORANGE, 600, 'start')
    return fig


def clocks():
    fig = Figure(558)
    fig.text(580, 43, '学习率越小，每轮改变越少。同一段学习过程需要更多轮次。', 26, INK, 700)
    fig.text(580, 86, '五人图  ·  逆温度为 0  ·  初值全为 0  ·  受托人的守信估值', 20, SUB)
    for j, title in enumerate(('(a)  横轴为实际轮次，曲线速度不同', '(b)  横轴为轮次乘学习率，曲线重合')):
        left = 15+574*j
        fig.box(left, 109, 554, 366)
        fig.text(left+277, 149, title, 22, INK, 700)
        x0, y0 = left+80, 395
        for k in range(5):
            y = y0-52*k
            fig.path([(x0, y), (x0+433, y)], '#dbe6ec')
            fig.text(x0-10, y+6, f'{.09*k:g}', 18, SUB, 500, 'end')
            fig.text(x0+433*k/4, 423, f'{(1 if j else 25)*k:g}', 18, SUB)
        fig.text(x0+213, 460, ['连续轮次 t', '辅助时间 u = ηt'][j], 20)
        for eta, color, dash in ((.1, GREEN, 'none'), (.05, BLUE, '12 8'), (.01, ORANGE, '3 8')):
            pts = []
            for k in range(201):
                t = k/200*(4/eta if j else 100)
                value = tau_zero(eta, t)[1]
                pts.append((x0+433*k/200, y0-value*208/.36))
            fig.path(pts, color, 4, dash)
            if not j:
                fig.text(pts[-1][0]-6, pts[-1][1]+(-10 if eta == .1 else 26), f'η = {eta}', 17, color, 700, 'end')
        if j:
            fig.text(x0+271, y0-66, '三种 η 匹配同一条解析曲线', 18, SUB)
    fig.text(580, 527, '纵轴均为守信 Q 值。只画连续方程的解析解，随机单次轨迹仍有波动。', 20, SUB)
    return fig


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    folder = cli.parse_args().out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for name, build in [('increments', increments), ('drift_layers', layers), ('rounds', clocks)]:
        build().save(folder, 'ch3_'+name)
