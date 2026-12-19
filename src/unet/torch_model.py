"""Optional PyTorch U-Net definition — NOT RUN in this repo.
Requires torch + labelled image/mask pairs to train end-to-end."""
try:
    import torch, torch.nn as nn
    class Block(nn.Module):
        def __init__(self,cin,cout):
            super().__init__()
            self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.ReLU(),
                                   nn.Conv2d(cout,cout,3,padding=1),nn.ReLU())
        def forward(self,x): return self.net(x)
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1,self.e2,self.bn=Block(1,8),Block(8,16),Block(16,16)
            self.d2,self.d1=Block(32,16),Block(24,8)
            self.head=nn.Conv2d(8,1,1); self.pool=nn.MaxPool2d(2)
            self.up=nn.Upsample(scale_factor=2,mode="nearest")
        def forward(self,x):
            e1=self.e1(x); e2=self.e2(self.pool(e1)); bn=self.bn(self.pool(e2))
            d2=self.d2(torch.cat([self.up(bn),e2],1))
            d1=self.d1(torch.cat([self.up(d2),e1],1))
            return self.head(d1)
    TORCH_AVAILABLE=True
except Exception:  # pragma: no cover
    UNet=None; TORCH_AVAILABLE=False
