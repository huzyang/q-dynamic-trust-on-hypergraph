"""第 3.4 节。用有理数核对原始双重求和、分式和有限多项式，另核对已有浮点实现。"""
from fractions import Fraction as F
from itertools import product
from math import comb

from experiments.configurations.check_rewards import reward
from src.trust import Game, targets


def phi(b, w, x):
    """式 (3.55)。b 是 g_B，x=0 或 w=1 时也可直接使用。"""
    z = 1 + (w-1)*x
    return sum((z**j for j in range(b)), F(0)) / b


def quotient(b, w, x):
    """式 (3.51)。仅用作有理数核对，接近可去奇点时浮点计算优先用 phi。"""
    if w == 1 or x == 0:
        return F(1)
    return ((1+(w-1)*x)**b - 1) / (b*(w-1)*x)


def analytic(b, c, w, x, y, lam):
    """定理 1。返回投资、不投资、守信、失信四个收益，顺序与模拟器一致。"""
    a = phi(b, w, x)
    base = F(b, c)*x*a
    return (y*(1+lam*a)-1, F(0), lam*base, base)


def binomial(m, p):
    """包括 m=0 和概率边界的所有质量。"""
    return [comb(m, j)*p**j*(1-p)**(m-j) for j in range(m+1)]


def direct(b, c, w, x, y, lam, action):
    """式 (3.30)–(3.33)。按角色减去焦点，以第 3.2 节的逐笔产出结算。"""
    weights_n = binomial(b - int(action in 'IN'), x)
    weights_h = binomial(c - int(action in 'TU'), y)
    return sum(p*q*reward(((n, h),), action, c, w, lam)
               for n, p in enumerate(weights_n) if p
               for h, q in enumerate(weights_h) if q)


def grid():
    return product((1, 2, 3, 5, 8), (1, 2, 4),
                   (F(1, 2), F(99, 100), F(1), F(101, 100), F(3, 2)),
                   (F(0), F(1, 5), F(1, 2), F(3, 5), F(1)),
                   (F(0), F(1, 3), F(1, 2), F(1)), (F(3, 5), F(4, 5)))


def verify():
    checks, worst = 0, 0.
    for args in grid():
        b, c, w, x, y, lam = args
        if quotient(b, w, x) != phi(b, w, x):
            raise ArithmeticError(('非线性函数的两种写法不一致', args))
        model = Game(w=float(w), r=float(lam), tau=(1., 1.))
        legacy = targets(float(x), float(y), b, c, model).ravel()
        for a, exact, floating in zip('INTU', analytic(*args), legacy, strict=True):
            original = direct(*args, a)
            if original != exact:
                raise ArithmeticError((args, a, original, exact))
            err = abs(float(exact) - floating)
            if not err <= 1e-12:
                raise ArithmeticError(('浮点实现不符', args, a, err))
            worst = max(worst, err)
            checks += 1
    return checks, worst


if __name__ == '__main__':
    for b in (2, 3):
        args = (b, 2, F(3, 2), F(1, 2), F(1, 2), F(3, 5))
        a = phi(b, args[2], args[3])
        print(f'g_B={b}  人均期望产出 {a}  期望总产出 {b*args[3]*a}'
              f'  收益 I N T U', *(str(v) for v in analytic(*args)))
    count, diff = verify()
    print(f'原始求和与解析式完全一致 {count} 项，targets 最大绝对误差 {diff:.5g}')
