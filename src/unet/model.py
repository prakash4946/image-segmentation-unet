"""U-Net forward pass in numpy + trained logistic readout.

Encoder conv blocks (im2col conv, ReLU), 2x2 max-pooling, decoder
nearest-neighbour upsampling with skip-connection concatenation.
Conv weights are fixed seeded random features (not trained — training
a full U-Net needs autograd); a per-pixel logistic regression readout
on the decoder features IS trained by gradient descent. This is
stated plainly in the README.
"""
import numpy as np

def conv2d(x, W, b, pad=1):
    """x (Cin,H,W), W (Cout,Cin,k,k) -> (Cout,H,W), stride 1."""
    Cin,H,Wd=x.shape; Cout,_,k,_=W.shape
    xp=np.pad(x,((0,0),(pad,pad),(pad,pad)))
    cols=np.empty((Cin*k*k,H*Wd))
    idx=0
    for c in range(Cin):
        for dy in range(k):
            for dx in range(k):
                cols[idx]=xp[c,dy:dy+H,dx:dx+Wd].ravel(); idx+=1
    out=W.reshape(Cout,-1)@cols+b[:,None]
    return out.reshape(Cout,H,Wd)

def relu(x): return np.maximum(x,0)
def maxpool2(x):
    C,H,W=x.shape; return x.reshape(C,H//2,2,W//2,2).max(axis=(2,4))
def upsample2(x):
    return np.repeat(np.repeat(x,2,axis=1),2,axis=2)

class NumpyUNet:
    """Channels 1->8 (32x32), pool, 8->16 (16x16), pool, 16->16 (8x8)
    bottleneck, up+skip(16) ->16, up+skip(8) ->8 decoder features."""
    def __init__(self, seed=0):
        rng=np.random.default_rng(seed)
        def conv(cin,cout):
            scale=np.sqrt(2/(cin*9))
            return rng.normal(0,scale,(cout,cin,3,3)), np.zeros(cout)
        self.w={}
        for name,cin,cout in [("e1a",1,8),("e1b",8,8),("e2a",8,16),("e2b",16,16),
                              ("ba",16,16),("bb",16,16),("d2a",32,16),("d2b",16,16),
                              ("d1a",24,8),("d1b",8,8)]:
            self.w[name]=conv(cin,cout)
    def _block(self,x,a,b):
        W1,b1=self.w[a]; W2,b2=self.w[b]
        return relu(conv2d(relu(conv2d(x,W1,b1)),W2,b2))
    def forward(self,image):
        """image (H,W) -> dict of stage shapes + decoder features (8,H,W)."""
        x=image[None]
        e1=self._block(x,"e1a","e1b")            # 8x32x32  skip1
        e2=self._block(maxpool2(e1),"e2a","e2b") # 16x16x16 skip2
        bn=self._block(maxpool2(e2),"ba","bb")   # 16x8x8
        d2=self._block(np.concatenate([upsample2(bn),e2],axis=0),"d2a","d2b")
        d1=self._block(np.concatenate([upsample2(d2),e1],axis=0),"d1a","d1b")
        return {"skip1":e1.shape,"skip2":e2.shape,"bottleneck":bn.shape,
                "decoder2":d2.shape,"features":d1}
    def features(self,images):
        return np.stack([self.forward(im)["features"] for im in images])  # N,8,H,W

def dice_score(pred, true):
    pred=pred.astype(bool); true=true.astype(bool)
    denom=pred.sum()+true.sum()
    return float(2*(pred&true).sum()/denom) if denom else 1.0
def iou_score(pred,true):
    pred=pred.astype(bool); true=true.astype(bool)
    union=(pred|true).sum()
    return float((pred&true).sum()/union) if union else 1.0

class LogisticReadout:
    """Per-pixel logistic regression on U-Net features (+raw intensity)."""
    def __init__(self, n_feat):
        self.w=np.zeros(n_feat); self.b=0.0
    def _design(self, feats, images):
        # feats N,C,H,W ; append raw image channel; -> (N*H*W, C+1)
        x=np.concatenate([feats,images[:,None]],axis=1)
        return x.transpose(0,2,3,1).reshape(-1,x.shape[1])
    def fit(self, feats, images, masks, epochs=60, lr=0.5, l2=1e-4):
        X=self._design(feats,images); y=masks.ravel()
        mu,sd=X.mean(0),X.std(0)+1e-9; self.mu,self.sd=mu,sd; X=(X-mu)/sd
        # class weighting: foreground is the minority
        w_pos=float((y==0).sum()/max((y==1).sum(),1)); sw=np.where(y==1,w_pos,1.0)
        for ep in range(epochs):
            p=1/(1+np.exp(-(X@self.w+self.b)))
            err=(p-y)*sw; n=sw.sum()
            self.w-=lr*(X.T@err/n+l2*self.w); self.b-=lr*err.sum()/n
        return self
    def predict_proba(self, feats, images):
        X=(self._design(feats,images)-self.mu)/self.sd
        p=1/(1+np.exp(-(X@self.w+self.b)))
        return p.reshape(images.shape)

def threshold_sweep(probs, masks, thresholds=None):
    """Mean Dice at each threshold — for choosing an operating point
    on TRAIN/validation data only, never on the test set."""
    if thresholds is None: thresholds=np.linspace(0.1,0.9,17)
    rows=[]
    for t in thresholds:
        dice=np.mean([dice_score(probs[i]>t,masks[i]) for i in range(len(masks))])
        rows.append((float(t),float(dice)))
    return rows

def best_threshold(probs, masks):
    rows=threshold_sweep(probs,masks)
    return max(rows,key=lambda r:r[1])

def per_image_scores(pred, masks):
    """Distribution of per-image Dice/IoU (mean alone hides failures)."""
    dice=np.array([dice_score(pred[i],masks[i]) for i in range(len(masks))])
    iou=np.array([iou_score(pred[i],masks[i]) for i in range(len(masks))])
    return {"dice_min":round(float(dice.min()),4),"dice_p10":round(float(np.percentile(dice,10)),4),
            "dice_median":round(float(np.median(dice)),4),
            "iou_min":round(float(iou.min()),4),"iou_median":round(float(np.median(iou)),4)}
