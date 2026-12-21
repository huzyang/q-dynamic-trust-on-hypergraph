"""Independent checks of the equilibrium derivation and interval proof."""
from decimal import Decimal
from itertools import product
import unittest
import numpy as np
from numpy.testing import assert_allclose
from src.trust import Game, policy, targets
from src.equilibria import (response, state, velocity, jacobian, factors, cubic,
                            critical_ratio, residual)
from experiments.certify import evaluate, iv, isolate, Interval, classify


def finite_jac(fun,q,step=1e-5):
    return np.column_stack([(fun(q-2*h)-8*fun(q-h)+8*fun(q+h)-fun(q+2*h))/(12*step)
                            for h in step*np.eye(len(q))])


class Equilibria(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cover, cls.boxes = isolate()
        cls.roots = [float(b.lo) for b in cls.boxes]

    def test_whole_interval(self):
        last = 0
        for lo,hi,method,sign,left,right,count in self.cover:
            self.assertEqual(lo,last)
            self.assertGreater(hi,lo)
            last=hi
            res,_,_,_,c,_=evaluate(Interval(lo,hi))
            indicator=res if method=='exclude' else c
            self.assertIn(sign,(-1,1))
            self.assertEqual(indicator.sign(),sign)
            if method=='monotone':
                self.assertEqual([left,right],[evaluate(iv(t))[0].sign() for t in (lo,hi)])
                self.assertNotIn(0,[left,right])
                self.assertEqual(count,int(left!=right))
                if count:
                    self.assertEqual(sign,right)
            else:
                self.assertEqual(count,0)
        self.assertEqual(last,1)
        self.assertEqual(sum(row[-1] for row in self.cover),3)
        for box in self.boxes:
            self.assertLessEqual(box.hi-box.lo,Decimal('1e-22'))
            self.assertEqual(evaluate(iv(box.lo))[0].sign()*evaluate(iv(box.hi))[0].sign(),-1)
        self.assertEqual([classify(b)['type'] for b in self.boxes],['stable','unstable','threshold'])

    def test_crossing(self):
        x = self.roots[-1]
        args=(x,4,4,Game(1.5,.8,(30.,1.)))
        ratio=critical_ratio(*args)
        lo,hi=map(float,classify(self.boxes[-1])['critical_ratio'])
        self.assertLess(abs(ratio-(lo+hi)/2),3e-14)
        for perturb in (-.0001,0,.0001):
            eig=np.linalg.eigvals(jacobian(x,4,4,Game(1.5,.8,(30,1),(ratio+perturb,1))))
            self.assertEqual(np.sum(abs(eig.imag)>.6),2)
            if perturb:
                self.assertGreater(perturb*max(eig.real),0)
            else:
                self.assertLess(abs(max(eig.real)),1e-12)

    def test_equilibrium_algebra(self):
        params=[(x,4,4,Game(1.5,.8,(30.,1.),(a,b))) for x,a,b in
                product(self.roots,[.2,1.,4.],[.5,1.7])]
        for gi,gt,w,tau in product([1,2,5],[1,4],[.4,1.],[(0.,.5),(3.,0.),(2.,4.)]):
            game=Game(w,.7,tau,(.37,1.13))
            lo,hi=0.,1.
            for _ in range(60):
                mid=(lo+hi)/2
                if residual(mid,gi,gt,game)>0:
                    hi=mid
                else:
                    lo=mid
            params.append((mid,gi,gt,game))
        for x,gi,gt,g in params:
            args=(x,gi,gt,g)
            q=state(*args)
            assert_allclose(velocity(q,gi,gt,g),0,atol=1e-13)
            j=jacobian(*args)
            assert_allclose(j,finite_jac(lambda z:velocity(z,gi,gt,g),q),atol=3e-9,rtol=1e-9)
            assert_allclose(np.poly(j/g.alpha[1]),np.convolve(cubic(*args),
                [1,g.alpha[0]*(1-x)/g.alpha[1]]),atol=1e-10)
            slope=(residual(x+1e-6,gi,gt,g)-residual(x-1e-6,gi,gt,g))/2e-6
            assert_allclose(factors(*args)[2],slope,atol=1e-8)
            crit=critical_ratio(*args)
            self.assertEqual(max(np.linalg.eigvals(j).real)<0,crit is not None and g.alpha[0]/g.alpha[1]<crit)

    def test_weighted_atomic_spectrum(self):
        game=Game(1.5,.8,(30.,1.),(.7,1.))
        for x in self.roots:
            q=state(x,4,4,game).reshape(2,2)
            def field(v):
                a=v.reshape(4,2)
                h=policy(a,2,game)
                t=targets(.4*h[0]+.6*h[1],.7*h[2]+.3*h[3],4,4,game)
                return ((np.repeat(t,2,axis=0)-a)*np.array([.7,.7,1,1])[:,None]*
                        np.column_stack((h,1-h))).ravel()
            mat=finite_jac(field,np.repeat(q,2,axis=0).ravel())
            y=response(x,4,4,game)[4]
            modes=[-.7*x,-.7*(1-x),-y,-(1-y)]
            assert_allclose(np.poly(mat),np.convolve(np.poly(jacobian(x,4,4,game)),np.poly(modes)),
                            atol=1e-8,rtol=1e-8)

    def test_local_response(self):
        from experiments.sensitivity import sensitivity_rows, equilibrium
        from src.equilibria import payoff_sensitivity
        for tau,x,y,dx,dy,h,nx,ny in sensitivity_rows():
            self.assertLess(dy,0)
            self.assertEqual(dx>0,tau==1)
            assert_allclose([dx,dy],[nx,ny],rtol=0,atol=1e-9)
        # Independently vary group composition and allow either policy to be uniform.
        for m,n,w,tau in product((1,2,5),(1,3),(.5,1.,1.2),[(0.,2.),(.5,0.),(.5,2.)]):
            g=Game(w,.7,tau)
            x,_=equilibrium(m,n,g)
            h=1e-5
            a,b=[np.array(equilibrium(m,n,Game(w+sign*h,g.r,tau))) for sign in (-1,1)]
            assert_allclose(payoff_sensitivity(x,m,n,g),(b-a)/(2*h),atol=2e-9,rtol=0)
