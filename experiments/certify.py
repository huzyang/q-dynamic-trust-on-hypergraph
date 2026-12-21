"""Outward-rounded audit for one explicit example, independent of NumPy.

Decimal inputs denote exact rationals. Arithmetic uses floor/ceiling at 60
digits. Decimal.exp is correctly rounded to nearest, so move out one ulp.
No interval is discarded on the strength of a small width.
"""
from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
import csv
import json

OUT = Path(__file__).resolve().parents[1]/'outputs'/'equilibria'
DOWN,UP=Context(prec=60,rounding=ROUND_FLOOR),Context(prec=60,rounding=ROUND_CEILING)


def iv(x):
    return x if isinstance(x,Interval) else Interval(x)


class Interval:
    def __init__(self, lo, hi=None):
        self.lo,self.hi=D(lo),D(lo if hi is None else hi)
        assert self.lo<=self.hi and self.lo.is_finite() and self.hi.is_finite()

    def __add__(self,other):
        y=iv(other)
        return Interval(DOWN.add(self.lo,y.lo),UP.add(self.hi,y.hi))
    __radd__=__add__

    def __neg__(self):
        return Interval(self.hi.copy_negate(),self.lo.copy_negate())

    def __sub__(self,other):
        return self+(-iv(other))

    def __rsub__(self,other):
        return iv(other)+(-self)

    def __mul__(self,other):
        y=iv(other)
        ends=[(i,j) for i in (self.lo,self.hi) for j in (y.lo,y.hi)]
        return Interval(min(DOWN.multiply(*p) for p in ends),max(UP.multiply(*p) for p in ends))
    __rmul__=__mul__

    def __truediv__(self,other):
        y=iv(other)
        if y.lo<=0<=y.hi:
            raise ZeroDivisionError
        return self*Interval(DOWN.divide(1,y.hi),UP.divide(1,y.lo))

    def exp(self):
        return Interval(DOWN.next_minus(DOWN.exp(self.lo)),UP.next_plus(UP.exp(self.hi)))

    def sign(self):
        return 1 if self.lo>0 else -1 if self.hi<0 else 0

    def pair(self):
        return [str(self.lo),str(self.hi)]


def evaluate(x):
    # gI=gT=4, w=3/2, r=4/5, tauI=30, tauT=1
    r=iv('0.8')
    z=1+x/2
    a=(1+z+z*z+z*z*z)/4
    ap=(1+2*z+3*z*z)/8
    y=iv(1)/(1+(x*a/5).exp())
    u=(1+r*a)*y-1
    # sign of x-sigma(30u) including endpoints
    residual=x-(1-x)*(30*u).exp()
    slope=30*x*(1-x)
    l=y*(1-y)
    p=1-r*y*ap*slope
    f=(1+r*a)*l*z*z*z*slope
    b=p+f*(1-y-r*y)
    c=p+f/5
    return residual,y,p,b,c,l


def isolate():
    todo=[(D(0),D(1),0)]
    proof=[]
    roots=[]
    while todo:
        lo,hi,depth=todo.pop()
        if depth>70:
            raise ArithmeticError("Unresolved cell")
        residual,_,_,_,c,_=evaluate(Interval(lo,hi))
        if residual.sign():
            proof.append([lo,hi,'exclude',residual.sign(),0,0,0])
            continue
        if c.sign():
            left,right=(evaluate(iv(t))[0].sign() for t in (lo,hi))
            if left and right:
                count=int(left!=right)
                proof.append([lo,hi,'monotone',c.sign(),left,right,count])
                if count:
                    roots.append(refine(lo,hi,left))
                continue
        mid=DOWN.divide(DOWN.add(lo,hi),2)
        assert lo<mid<hi
        todo.extend([(mid,hi,depth+1),(lo,mid,depth+1)])
    return proof,roots


def refine(lo,hi,left):
    while UP.subtract(hi,lo)>D('1e-22'):
        mid=DOWN.divide(DOWN.add(lo,hi),2)
        sign=evaluate(iv(mid))[0].sign()
        if not sign or not lo<mid<hi:
            raise ArithmeticError('Bisection inconclusive')
        if sign==left:
            lo=mid
        else:
            hi=mid
    return Interval(lo,hi)


def hurwitz(x,ratio):
    _,_,p,b,c,l=evaluate(x)
    z=x*ratio
    return (1+z*p)*(l+z*b)-z*l*c


def classify(x):
    _,y,p,b,c,l=evaluate(x)
    info={name:q.pair() for name,q in zip(['x','y','P','B','C','L'],[x,y,p,b,c,l])}
    if c.sign()==-1:
        info['type']='unstable'
    elif c.sign()==1 and p.sign()==1:
        info['type']='stable'
    elif c.sign()==1 and p.sign()==-1:
        info['type']='threshold'
        lo,hi=D('0'),D('0.875')
        assert (1+x*hi*p).lo>0 and hurwitz(x,hi).hi<0
        while UP.subtract(hi,lo)>D('1e-14'):
            mid=DOWN.divide(DOWN.add(lo,hi),2)
            sign=hurwitz(x,mid).sign()
            if not sign:
                raise ArithmeticError('Increase root accuracy')
            if sign>0:
                lo=mid
            else:
                hi=mid
        info['critical_ratio']=[str(lo),str(hi)]
    else:
        raise ArithmeticError('Unclassified root')
    return info


def main():
    proof,roots=isolate()
    assert len(roots)==3
    info=list(map(classify,roots))
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'cover.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('lo hi method sign left_sign right_sign roots'.split())
        w.writerows(proof)
    (OUT/'certificate.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Cells:',len(proof))
    for row in info:
        print(*(str(row[k][0])[:16] for k in ['x','y','P','B','C']),row['type'],row.get('critical_ratio'))


if __name__=='__main__':
    main()
