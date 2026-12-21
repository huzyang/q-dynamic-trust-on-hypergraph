"""Check local w-response against an independent binomial-sum equilibrium equation."""
from math import comb, exp
from src.trust import Game
from src.equilibria import payoff_sensitivity
from experiments.stability import write


def equilibrium(gi,gt,game):
    def rhs(x):
        vals=[sum(game.w**j for j in range(n)) for n in range(gi+1)]
        def p(n,b):
            return comb(n,b)*x**b*(1-x)**(n-b)
        d=sum(p(gi,b)*vals[b] for b in range(gi+1))/gt
        a=sum(p(gi-1,b)*vals[b+1]/(b+1) for b in range(gi))
        y=1/(1+exp(game.tau[1]*(1-game.r)*d))
        return 1/(1+exp(-game.tau[0]*((1+game.r*a)*y-1))),y
    lo,hi=0.,1.
    for _ in range(65):
        mid=(lo+hi)/2
        if rhs(mid)[0]>mid:
            lo=mid
        else:
            hi=mid
    return mid,rhs(mid)[1]


def sensitivity_rows():
    for tau in (1.,6.):
        g=Game(1.,.5,(.5,tau))
        x,y=equilibrium(2,1,g)
        dx,dy=payoff_sensitivity(x,2,1,g)
        for h in (1e-3,1e-4,1e-5):
            a,b=[equilibrium(2,1,Game(1+s*h,g.r,g.tau)) for s in (-1,1)]
            yield [tau,x,y,dx,dy,h,(b[0]-a[0])/(2*h),(b[1]-a[1])/(2*h)]


if __name__=='__main__':
    write('sensitivity.csv','tau_T x y dx_dw dy_dw step dx_numeric dy_numeric',sensitivity_rows())
