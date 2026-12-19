from pathlib import Path
import numpy as np
import pandas as pd

def main():
    rng=np.random.default_rng(42); n=1200; y=rng.binomial(1,.22,n)
    df=pd.DataFrame({"dur":np.maximum(0,rng.normal(y*1.5+.4,.7,n)),
      "sbytes":np.maximum(0,rng.normal(y*250+100,90,n)),
      "dbytes":np.maximum(0,rng.normal(y*180+120,85,n)),
      "proto":rng.choice(["tcp","udp","icmp"],n),
      "state":np.where(y==1,rng.choice(["FIN","INT","CON"],n),rng.choice(["CON","FIN"],n)),
      "label":y,"attack_cat":np.where(y==1,rng.choice(["Fuzzers","DoS","Worms"],n),"Normal")})
    path=Path("data/raw/synthetic_smoke.csv"); path.parent.mkdir(parents=True,exist_ok=True); df.to_csv(path,index=False)
    print(f"Created {path} ({n} synthetic rows). Use only for a software smoke test, not research results.")
if __name__=="__main__": main()
