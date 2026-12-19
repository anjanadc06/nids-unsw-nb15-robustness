import argparse, json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from sklearn.model_selection import train_test_split
from src.common import read_csv, resolve_target, make_features, models, evaluate, save_curves, summary, SEED

def main():
    p=argparse.ArgumentParser(description="Compare binary network intrusion detection models.")
    p.add_argument("--data",help="Single CSV; uses stratified random split.")
    p.add_argument("--train",help="Training CSV for an existing split.")
    p.add_argument("--test",help="Test CSV for an existing split.")
    p.add_argument("--target",default=None)
    p.add_argument("--test-size",type=float,default=.25)
    p.add_argument("--sample-frac",type=float,default=1.0,help="<1 is only for smoke tests.")
    p.add_argument("--output",default="outputs")
    a=p.parse_args()
    if bool(a.data)==bool(a.train or a.test): p.error("Use --data OR both --train and --test.")
    if not 0<a.test_size<1: p.error("--test-size must be in (0,1).")
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if a.data:
        df=read_csv(a.data,a.sample_frac); target=resolve_target(df,a.target)
        X,y,num,cat=make_features(df,target)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=a.test_size,random_state=SEED,stratify=y)
        exp="random_split"
    else:
        if not a.train or not a.test: p.error("Both --train and --test are required.")
        tr=read_csv(a.train,a.sample_frac); te=read_csv(a.test,a.sample_frac)
        target=resolve_target(tr,a.target)
        if target not in te: p.error(f"Test file lacks target {target!r}.")
        Xtr,ytr,num,cat=make_features(tr,target); Xte,yte,_,_=make_features(te,target)
        Xte=Xte.reindex(columns=Xtr.columns); exp="official_split"
    if ytr.nunique()<2: p.error("Training data must contain both classes.")
    rows=[]; scores={}
    for name,model in models(num,cat).items():
        print(f"Training {name}...")
        model.fit(Xtr,ytr)
        row,score=evaluate(model,Xte,yte,name,exp,out); rows.append(row)
        if score is not None: scores[name]=score
        print(f"{name}: macro-F1={row['macro_f1']:.4f}, attack recall={row['attack_recall']:.4f}")
    metrics=pd.DataFrame(rows); metrics.to_csv(out/"metrics.csv",index=False)
    save_curves(yte,scores,exp,out); summary(metrics,out/"summary.md")
    meta={"created_utc":datetime.now(timezone.utc).isoformat(),"seed":SEED,"target":target,"experiment":exp,
      "train_rows":len(Xtr),"test_rows":len(Xte),"feature_count":Xtr.shape[1],"sample_frac":a.sample_frac,
      "train_path":a.train,"test_path":a.test,"data_path":a.data,
      "train_distribution":{str(k):int(v) for k,v in ytr.value_counts().items()},
      "test_distribution":{str(k):int(v) for k,v in yte.value_counts().items()},
      "note":"Sampled runs are smoke tests; official split is not automatically chronological."}
    (out/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"Outputs written to {out.resolve()}")
if __name__=="__main__": main()
