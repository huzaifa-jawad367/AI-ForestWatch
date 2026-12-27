import unittest
import numpy as np
from .metrics import *


class AuditTests(unittest.TestCase):
    def test_coordinates(self):
        a=np.arange(256*256).reshape(256,256)
        np.testing.assert_array_equal(a,reconstruct([a[r:r+128,c:c+128] for r,c in [(0,0),(0,128),(128,0),(128,128)]]))
    def test_unknown_and_confusion(self):
        y=np.array([[0,1,255],[1,0,255]],np.uint8);p=np.array([[0,0,1],[1,1,0]],bool)
        np.testing.assert_array_equal(confusion(y,p),[1,1,1,1]);self.assertEqual(scores(confusion(y,p))['iou_forest'],1/3)
        self.assertEqual(scores(confusion(y,p))['f1_forest'],.5)
        self.assertEqual(error_overlap(y,p,p)['intersection'],2)
    def test_overlap_rescue_oracle(self):
        y=np.array([[0,1,0,1]],np.uint8);a=np.array([[1,0,0,1]],bool);b=np.array([[0,0,1,1]],bool)
        self.assertEqual(error_overlap(y,a,b)['jaccard'],1/3)
        r=rescue(y,a,b);self.assertEqual((r['rescued'],r['harmed']),(1,1))
        errors=np.stack([a!=y,b!=y]);self.assertEqual((~errors.all(0)).sum(),3)
        self.assertEqual(error_overlap(y,y.astype(bool),y.astype(bool))['jaccard'],1)
    def test_boundaries(self):
        y=np.array([[255,0],[255,0]],np.uint8);self.assertFalse(known_boundary(y).any())
        y[1,1]=1;self.assertEqual(known_boundary(y).sum(),2)
    def test_alignment(self):
        with self.assertRaises(ValueError):aligned(dict(source_id='a',image_sha256='x',mask_sha256='a'),dict(source_id='a',image_sha256='y',mask_sha256='a'))
        with self.assertRaises(ValueError):aligned(dict(source_id='a',image_sha256='x',mask_sha256='a'),dict(source_id='a',image_sha256='x',mask_sha256='b'))
    def test_membership(self):self.assertEqual(membership(True,'test'),'unknown')
    def test_bootstrap_tiles(self):
        a=np.array([[10,2,3,5],[20,1,4,8]]);np.testing.assert_allclose(paired_bootstrap(a,a),[0,0])
    def test_regions_and_all_model_denominators(self):
        y=np.array([[0,1,255],[1,0,255]],np.uint8)
        a=np.array([[1,0,1],[1,0,1]],bool);b=np.array([[1,1,0],[0,0,0]],bool)
        v=y!=255;e=np.stack([v&(a!=y),v&(b!=y)])
        self.assertEqual(int(e.all(0).sum()),1);self.assertEqual(int(e.any(0).sum()),3)
        np.testing.assert_array_equal(confusion(y,a),confusion(y[:1],a[:1])+confusion(y[1:],a[1:]))
        patterns=np.zeros(y.shape,np.uint64)
        for i in range(2):patterns|=e[i].astype(np.uint64)<<np.uint64(i)
        self.assertEqual(int((patterns[v]==3).sum()),1)
    def test_mapping_softmax(self):
        import torch
        from utils.labels import encode_segmentation_target
        y,_=encode_segmentation_target(torch.tensor([[[0,1,2]]]),mask_unknown_labels=True)
        self.assertEqual(y.tolist(),[[[-100,0,1]]])
        p=torch.tensor([[-1.,2.]]).softmax(1);self.assertTrue(p[0,1]>=.5);self.assertAlmostEqual(float(p.sum()),1.)


if __name__=='__main__':unittest.main()
