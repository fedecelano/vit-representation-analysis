"""CPU synthetic tests; run: python -m unittest test_concentric_attention_analysis.py"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import concentric_attention_analysis as c


def overlap(b):
    x,y=np.meshgrid(np.arange(24)*14,np.arange(24)*14)
    return (np.maximum(0,np.minimum(x+14,b[2])-np.maximum(x,b[0])) *
            np.maximum(0,np.minimum(y+14,b[3])-np.maximum(y,b[1]))).ravel()


class TestContext(unittest.TestCase):
    def test_partition(self):
        for b in ([51.5,23.2,103.7,212.8],[0,0,3,4],[0,0,336,336],[14,14,322,322]):
            w=c.ring_weights(b,overlap)
            np.testing.assert_allclose(w[:5].sum(0),1,atol=1e-6)
            np.testing.assert_allclose(w[5],w[1]+w[2],atol=1e-6)
            np.testing.assert_allclose(w[0],overlap(b)/196,atol=1e-6)

    def test_uniform(self):
        w=torch.from_numpy(c.ring_weights([140,140,196,196],overlap))
        a=torch.full((12,2,577),1/577)
        v,cls=c.metrics_for_query(a,torch.tensor([2.,3.]),w)
        np.testing.assert_allclose(v[:,:,2],1,atol=1e-6)
        np.testing.assert_allclose(v[:,1:,4],1,atol=1e-6)
        self.assertTrue(np.isnan(v[:,0,3:]).all())
        np.testing.assert_allclose(v[:,:5,0].sum(1)+cls,1,atol=1e-6)
        np.testing.assert_allclose(v[:,1:5,3].sum(1),1,atol=1e-6)

    def test_full_box(self):
        w=torch.from_numpy(c.ring_weights([0,0,336,336],overlap))
        a=torch.full((12,1,577),1/577)
        v,_=c.metrics_for_query(a,torch.ones(1),w)
        np.testing.assert_allclose(v[:,1:,0],0)
        self.assertTrue(np.isnan(v[:,1:,2:]).all())

    def test_equivalence_original(self):
        torch.manual_seed(3)
        w=torch.from_numpy(c.ring_weights([80.5,100,150.5,166],overlap))
        a=torch.softmax(torch.randn(12,5,577),dim=-1); sw=torch.rand(5)
        v,cls=c.metrics_for_query(a,sw,w)
        pooled=torch.einsum('q,hqk->hk',sw/sw.sum(),a)
        p=pooled[:,1:]/pooled[:,1:].sum(-1,keepdim=True)
        mass=(p*w[0]).sum(-1)
        np.testing.assert_allclose(v[:,0,1],mass.numpy(),rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(v[:,0,2],(mass/w[0].mean()).numpy(),rtol=1e-6)
        np.testing.assert_allclose(cls,pooled[:,0].numpy(),rtol=1e-6)

    def test_near_only(self):
        w=torch.from_numpy(c.ring_weights([140,140,196,196],overlap))
        k=int(torch.nonzero(w[1]==1)[0])+1
        a=torch.zeros(12,1,577);a[:,:,k]=1
        v,_=c.metrics_for_query(a,torch.ones(1),w)
        np.testing.assert_allclose(v[:,1,3],1)
        np.testing.assert_allclose(v[:,2:5,3],0)

    def test_checkpoint_summary(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d);cache=output/'cache';cache.mkdir()
            w=torch.from_numpy(c.ring_weights([140,140,196,196],overlap))
            a=torch.full((12,1,577),1/577)
            v,cls=c.metrics_for_query(a,torch.ones(1),w)
            for i in range(2):
                c.save_image(cache/f'{i}.npz',np.repeat(v[None,None],12,axis=1),np.repeat(cls[None,None],12,axis=1),w.mean(1).numpy()[None],['1'],['car'])
            c.summarize(cache,output,10,42,(1,3,6))
            for p in ('context_attention_summary.csv','context_attention_contrasts.csv','context_region_areas.csv','01_attention_redistribution.png','02_spatial_enrichment.png','03_external_context.png'):
                self.assertGreater((output/p).stat().st_size,0)

if __name__=='__main__':unittest.main()
