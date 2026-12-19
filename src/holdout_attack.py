import argparse, json
from pathlib import Path
import pandas as pd
from src.common import read_csv, resolve_target, make_features, models, evaluate, save_curves, summary

def main():
    p=argparse.ArgumentParser(description="Binary detection with one attack category excluded from training.")
    p.add_argument("--train",required=True); p.add_argument("--test",required=True)
    p.add_argument("--target",default="label"); p.add_argument("--category-col",default="attack_cat")
    p.add_argument("--heldout-category",required=True); p.add_argument("--sample-frac",type=float,default=1.0)
    p.add_argument("--output",default="outputs/holdout"); a=p.parse_args()
    tr=read_csv(a.train,a.sample_frac); te=read_csv(a.test,a.sample_frac)
    for df,label in [(tr,"training"),(te,"test")]:
        if a.category_col not in df: p.error(f"{a.category_col!r} missing from {label} CSV.")
    if a.heldout_category not in tr[a.category_col].astype(str).unique():
        p.error(f"Category {a.heldout_category!r} not in training data. Available: {sorted(tr[a.category_col].astype(str).unique())}")
    if a.heldout_category not in te[a.category_col].astype(str).unique():
        p.error(f"Category {a.heldout_category!r} not in test data. Available: {sorted(te[a.category_col].astype(str).unique())}")
    keep=tr[a.category_col].astype(str)!=a.heldout_category
    tr2=tr.loc[keep].copy(); target=resolve_target(tr2,a.target)
    Xtr,ytr,num,cat=make_features(tr2,target); Xte,yte,_,_=make_features(te,target); Xte=Xte.reindex(columns=Xtr.columns)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rows=[]; scores={}
    exp=f"holdout_{a.heldout_category}"
    for name,model in models(num,cat).items():
        print(f"Training {name} for holdout experiment...")
        model.fit(Xtr,ytr); row,score=evaluate(model,Xte,yte,name,exp,out)
        row["heldout_category"]=a.heldout_category; row["train_rows_removed"]=int((~keep).sum()); rows.append(row)
        if score is not None: scores[name]=score
        print(f"{name}: macro-F1={row['macro_f1']:.4f}, attack recall={row['attack_recall']:.4f}")
    m=pd.DataFrame(rows); m.to_csv(out/"metrics.csv",index=False); summary(m,out/"summary.md")
    save_curves(yte,scores,exp,out)
    test_heldout_count = int((te[a.category_col].astype(str)==a.heldout_category).sum())
    meta={"experiment":"attack_category_holdout","target":target,"category_column":a.category_col,
      "heldout_category":a.heldout_category,"train_rows_original":len(tr),"train_rows_after_holdout":len(tr2),
      "heldout_rows_removed":int((~keep).sum()),"test_rows":len(te),
      "test_heldout_rows":test_heldout_count,
      "warning":"Binary detection of a held-out category is not the same as attack-category classification."}
    (out/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"Saved results to {out.resolve()}")
if __name__=="__main__": main()
