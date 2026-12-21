from fractions import Fraction as F
from itertools import combinations, product
import unittest
import numpy as np
from numpy.testing import assert_allclose
from src.trust import Graph, Game, Simulator, partner_graph, policy, transport, targets
from test_model_audit import local, draws, expected


class Dynamics(unittest.TestCase):
    def test_graph_validation(self):
        for edges in ([[0,0,2]], [[0,1,2],[1,0,2]], [[0,1,2],[0,1,3],[0,2,3]],
                      [[0,1,2]], [[0,1,4]]):
            with self.assertRaises(ValueError):
                Graph(2,2,2,edges)
        for m in (2,4,9):
            for fixed in (False,True):
                graph=partner_graph(m,fixed)
                assert_allclose(graph.degree, m)
                assert_allclose(graph.overlap()[:2*m], 1+1/m if fixed else 2/m)
                assert_allclose(graph.overlap()[2*m:], 2/m)

    def test_all_joint_profiles(self):
        # Independent scalar edge-by-edge reference. Includes zero investment edges.
        graphs = [partner_graph(2,k) for k in (False,True)]
        graphs.append(Graph(4,3,3,[i+t for i in combinations(range(4),3)
                                   for t in combinations(range(4,7),2)]))
        for g in graphs:
            a = np.array(list(product((False,True),repeat=g.n)))
            for w in (F(1,2),F(1),F(2)):
                game=Game(float(w),.8,(1.,2.),(.7,.3))
                sim=Simulator(g,game,.1)
                u=np.zeros(a.shape)
                for row, bits in zip(u,a):
                    for e in g.edges:
                        c,h=int(bits[e[:g.gi]].sum()),int(bits[e[g.gi:]].sum())
                        for j in e:
                            act=(('no','in') if j<g.ni else ('un','tr'))[int(bits[j])]
                            row[j]+=float(local(act,c,h,g.gt,w,F(4,5)))/g.degree[j]
                assert_allclose(sim.reward(a),u,atol=1e-14)
                q=np.full(a.shape+(2,),.25)
                ref=q.copy()
                for j in range(g.n):
                    for n in range(len(a)):
                        ref[n,j,int(not a[n,j])] += (.07 if j<g.ni else .03)*(u[n,j]-.25)
                assert_allclose(sim.step(q,np.where(a,.1,.9)),ref,atol=1e-14)

    def test_joint_configuration(self):
        # Multiply the joint generating polynomial independently of the draw enumeration.
        for fixed in (True,False):
            g=partner_graph(3,fixed)
            for i in (0,6):
                edges=[set(e)-{i} for e in g.edges if i in e]
                nbr=sorted(set.union(*edges))
                p=[F(int(j)+1,g.n+1) for j in nbr]
                cols=[{j for j in e if (j<g.ni)==inv} for e in edges for inv in (True,False)]
                law={(0,)*len(cols):F(1)}
                for j,h in zip(nbr,p):
                    new={}
                    for powers,coef in law.items():
                        shifted=tuple(a+(j in col) for a,col in zip(powers,cols))
                        for key,term in [(powers,coef*(1-h)),(shifted,coef*h)]:
                            new[key]=new.get(key,0)+term
                    law=new
                ref={}
                for bits,prob in draws(p):
                    selected={j for j,b in zip(nbr,bits) if b}
                    key=tuple(len(col & selected) for col in cols)
                    ref[key]=ref.get(key,0)+prob
                self.assertEqual(law,ref)
                self.assertEqual(sum(law.values()),1)
                for a,b in combinations(range(len(cols)),2):
                    def avg(fun):
                        return sum(fun(k)*w for k,w in law.items())
                    covariance=avg(lambda k:k[a]*k[b])-avg(lambda k:k[a])*avg(lambda k:k[b])
                    self.assertEqual(covariance,sum(h*(1-h) for j,h in zip(nbr,p)
                                                    if j in cols[a]&cols[b]))

    def test_partner_discrepancy(self):
        for fixed in (False,True):
            for m in (2,3,4):
                graph=partner_graph(m,fixed)
                partners=[e[1] for e in graph.edges if e[0]==0]
                sq=[]
                for h in product([F(1,10),F(9,10)],repeat=m):
                    u=sum(expected(2,1,F(3),F(4,5),h[j-m],F(1,2))['in']
                          for j in partners)/m
                    sq.append((u-F(1,10))**2)
                self.assertEqual(sum(sq)/len(sq),F(16,625)/(1 if fixed else m))

    def test_transport_uniform_policy(self):
        game=Game(1.7,.68,(0.,0.),(.8,1.3))
        q=np.array([[-1.,0.],[1.,1.],[0.,0.]])
        out=transport(q,2,[.2,.8,1.],3,2,game,2.,256)
        assert_allclose(policy(out,2,game),.5)
        mu=targets(.5,.5,3,2,game)[[0,0,1]]
        exact=mu+(q-mu)*np.exp(-np.array([.8,.8,1.3]))[:,None]
        assert_allclose(out[-1],exact,atol=1e-10,rtol=0)
