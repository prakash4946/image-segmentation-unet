import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from unet.model import NumpyUNet, dice_score, iou_score, conv2d, maxpool2, upsample2
from unet.data import make_dataset
class TestUNet(unittest.TestCase):
    def test_stage_shapes_and_skips(self):
        out=NumpyUNet().forward(np.random.default_rng(0).random((32,32)))
        self.assertEqual(out["skip1"],(8,32,32)); self.assertEqual(out["skip2"],(16,16,16))
        self.assertEqual(out["bottleneck"],(16,8,8)); self.assertEqual(out["features"].shape,(8,32,32))
    def test_pool_upsample_roundtrip_shape(self):
        x=np.arange(16.).reshape(1,4,4)
        self.assertEqual(maxpool2(x).shape,(1,2,2)); self.assertEqual(upsample2(maxpool2(x)).shape,(1,4,4))
    def test_conv_identity_kernel(self):
        x=np.random.default_rng(1).random((1,5,5)); W=np.zeros((1,1,3,3)); W[0,0,1,1]=1
        np.testing.assert_allclose(conv2d(x,W,np.zeros(1)),x,atol=1e-9)
    def test_dice_iou_extremes(self):
        a=np.array([[1,0],[0,1]],float)
        self.assertEqual(dice_score(a,a),1.0); self.assertEqual(iou_score(a,1-a),0.0)
    def test_dataset_masks_binary(self):
        X,Y=make_dataset(10,seed=2); self.assertTrue(set(np.unique(Y))<= {0.0,1.0})
        self.assertEqual(X.shape,(10,32,32))
if __name__=="__main__": unittest.main()
