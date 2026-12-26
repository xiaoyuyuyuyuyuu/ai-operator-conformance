import unittest
import numpy as np
from attention_semantics import attention, scalar_oracle


class Semantics(unittest.TestCase):
    def test_order_counterexample(self):
        q=np.array([[[[1.]]]])
        k=np.array([[[[-4.],[0.],[4.]]]])
        v=np.array([[[[0.],[1.],[999.]]]])
        kw=dict(bias=np.array([4.,2.,-4.]),mask=np.array([True,True,False]),softcap=1.,scale=1.)
        pre,p=attention(q,k,v,**kw)
        post,p2=attention(q,k,v,**kw, order="post")
        self.assertGreater(float(abs(pre-post).item()), .4)
        self.assertEqual(p[0,0,0,2], 0.)
        self.assertEqual(p2[0,0,0,2], 0.)

    def test_oracle_random_broadcast_gqa(self):
        for seed in range(20):
            r=np.random.default_rng(seed)
            q=r.normal(size=(2,4,3,7)).astype(np.float32)
            k=r.normal(size=(2,2,5,7)).astype(np.float32)
            v=r.normal(size=(2,2,5,6)).astype(np.float32)
            bias=r.normal(size=(1,4,1,5))
            mask=r.random((2,1,3,5))>.35
            mask[0,0,1,:]=False
            for cap in (0.,.5,3.):
                for order in ('pre','post'):
                    x,p=attention(q,k,v,bias=bias,mask=mask,softcap=cap,order=order)
                    y,a=scalar_oracle(q,k,v,bias=bias,mask=mask,softcap=cap,order=order)
                    np.testing.assert_allclose(x,y,atol=2e-12,rtol=2e-12)
                    np.testing.assert_allclose(p,a,atol=2e-12,rtol=2e-12)
                    self.assertTrue(np.isfinite(x).all())
                    np.testing.assert_array_equal(p[0,:,1],0.)
                    np.testing.assert_array_equal(x[0,:,1],0.)
                    np.testing.assert_array_equal(p[~np.broadcast_to(mask,p.shape)],0.)
                    np.testing.assert_allclose(p.sum(axis=-1),np.broadcast_to(mask,p.shape).any(axis=-1),atol=2e-15)

    def test_static_bias_cannot_reproduce_pre_cap_for_all_inputs(self):
        # Same query position and same B, with two different Q values.
        k=np.array([[[[1.],[0.]]]])
        v=np.array([[[[0.],[1.]]]])
        bias=np.array([1.,0.])
        shifts=[]
        for query_value in (-1.,3.):
            q=np.array([[[[query_value]]]])
            _,a=attention(q,k,v,bias=bias,softcap=1.,scale=1.)
            _,base=attention(q,k,v,softcap=1.,scale=1.)
            log_odds=lambda p: np.log(p[...,0]/p[...,1])
            shifts.append(float((log_odds(a)-log_odds(base)).item()))
        self.assertGreater(abs(shifts[0]-shifts[1]),.7)

    def test_softcap_disabled_matches(self):
        r=np.random.default_rng(7)
        q,k,v=[r.normal(size=(1,1,4,3)) for _ in range(3)]
        bias=r.normal(size=(4,4))
        a,_=attention(q,k,v,bias=bias,softcap=0.)
        b,_=attention(q,k,v,bias=bias,softcap=0.,order="post")
        np.testing.assert_array_equal(a,b)

    def test_absent_bias_backward_compatible(self):
        r=np.random.default_rng(4)
        q,k,v=[r.normal(size=(1,2,3,8)) for _ in range(3)]
        a,p=attention(q,k,v,softcap=.75)
        b,z=attention(q,k,v,softcap=.75,order="post")
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(p,z)

    def test_masked_poison(self):
        q=np.ones((1,1,2,3)); k=np.ones((1,1,3,3))
        v=np.ones((1,1,3,2))
        mask=np.array([[1,0,0],[0,0,0]],dtype=bool)
        a,_=attention(q,k,v,mask=mask,softcap=.5)
        v[:,:,1:]=1e12
        b,p=attention(q,k,v,mask=mask,softcap=.5)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(b[0,0,1],0.)
        np.testing.assert_array_equal(p[0,0,1],0.)

    def test_invalid_contract(self):
        q=k=v=np.ones((1,1,2,3))
        for kw in ({"bias":np.inf},{"mask":np.array(1)},{"softcap":-1},{"scale":0},{"order":"other"}):
            with self.assertRaises(ValueError):
                attention(q,k,v,**kw)

    def test_extreme_stable_logits(self):
        q=np.array([[[[1000.]]]])
        k=np.array([[[[1000.],[-1000.]]]])
        v=np.array([[[[5.],[9.]]]])
        y,p=attention(q,k,v,softcap=0.,scale=1.)
        self.assertEqual(y.item(),5.)
        np.testing.assert_array_equal(p,[[[[1.,0.]]]])

if __name__ == "__main__":
    unittest.main()
