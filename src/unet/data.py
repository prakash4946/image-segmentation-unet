"""Synthetic segmentation data: bright shapes on noisy background.

Images are 32x32 grayscale; mask=1 inside a circle/rectangle. Known
ground truth by construction — not medical/real imagery.
"""
import numpy as np

def make_sample(rng, size=32):
    yy,xx=np.mgrid[0:size,0:size]
    mask=np.zeros((size,size),bool)
    kind=rng.integers(0,3)
    cx,cy=rng.uniform(10,22,2)
    if kind==0:
        r=rng.uniform(5,9); mask=(xx-cx)**2+(yy-cy)**2<=r*r
    elif kind==1:
        w,h=rng.uniform(8,16,2); mask=(np.abs(xx-cx)<=w/2)&(np.abs(yy-cy)<=h/2)
    else:
        r=rng.uniform(6,10); mask=((xx-cx)**2+(yy-cy)**2<=r*r)&(yy<=cy+r*0.4)
    img=np.where(mask,rng.uniform(0.65,0.9),rng.uniform(0.05,0.25))
    img=img+rng.normal(0,0.08,(size,size))
    # smooth-ish background gradient so a global threshold is imperfect
    img=img+0.15*(xx/size)
    return np.clip(img,0,1).astype(float), mask.astype(float)

def make_dataset(n=240, seed=0, size=32):
    rng=np.random.default_rng(seed)
    X=[]; Y=[]
    for _ in range(n):
        x,y=make_sample(rng,size); X.append(x); Y.append(y)
    return np.array(X),np.array(Y)
