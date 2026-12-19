"""Train logistic readout on numpy U-Net features; evaluate Dice/IoU
vs a global-threshold baseline. Writes results.json."""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from unet.data import make_dataset
from unet.model import (NumpyUNet, LogisticReadout, dice_score, iou_score,
                        best_threshold, per_image_scores)

def main():
    Xtr,Ytr=make_dataset(200,seed=1); Xte,Yte=make_dataset(80,seed=99)
    net=NumpyUNet(seed=0)
    shapes={k:list(v) for k,v in net.forward(Xtr[0]).items() if k!="features"}
    Ftr=net.features(Xtr); Fte=net.features(Xte)
    readout=LogisticReadout(Ftr.shape[1]+1).fit(Ftr,Xtr,Ytr,epochs=400,lr=1.0)
    prob=readout.predict_proba(Fte,Xte)
    train_prob=readout.predict_proba(Ftr,Xtr)
    chosen_t,train_dice_at_t=best_threshold(train_prob,Ytr)  # train only
    pred=prob>chosen_t
    # threshold baseline tuned on train only
    best_t,best_d=0.5,-1
    for t in np.linspace(0.2,0.8,25):
        d=np.mean([dice_score(Xtr[i]>t,Ytr[i]) for i in range(len(Xtr))])
        if d>best_d: best_d,best_t=d,float(t)
    results={"dataset":"synthetic 32x32 shape masks (circles/rectangles), not real imagery",
      "train_images":len(Xtr),"test_images":len(Xte),"stage_shapes":shapes,
      "model":"numpy U-Net forward (fixed random conv features) + trained logistic readout",
      "test_dice":round(float(np.mean([dice_score(pred[i],Yte[i]) for i in range(len(Xte))])),4),
      "test_iou":round(float(np.mean([iou_score(pred[i],Yte[i]) for i in range(len(Xte))])),4),
      "threshold_baseline_t":round(best_t,3),
      "threshold_baseline_test_dice":round(float(np.mean([dice_score(Xte[i]>best_t,Yte[i]) for i in range(len(Xte))])),4),
      "foreground_fraction_test":round(float(Yte.mean()),4),
      "chosen_threshold_from_train":round(chosen_t,3),
      "per_image_test_scores":per_image_scores(pred,Yte)}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); return results
if __name__=="__main__": main()
