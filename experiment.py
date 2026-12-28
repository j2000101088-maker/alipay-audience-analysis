"""Offline A/A, A/B and sample-ratio diagnostics. All outcomes are synthetic.
Only the paired McNemar table is derived from the historical click aggregates.
Run from the project directory: python experiment.py
"""
from pathlib import Path
from math import sqrt, erfc, ceil
from statistics import NormalDist
import argparse
import pandas as pd
import numpy as np

SEED = 20261228
N = 64000
REPEATS = 10000
Z = NormalDist().inv_cdf(.975)


def plan(p, uplift):
    q = p + uplift
    m = (p+q)/2
    return ceil(((Z*sqrt(2*m*(1-m))+NormalDist().inv_cdf(.8)*
                  sqrt(p*(1-p)+q*(1-q)))/uplift)**2)


def srm(a, b):
    # Expected allocation 50:50, chi-square with 1 df.
    chi2 = (b-a)**2/(a+b)
    return chi2, erfc(sqrt(chi2/2))


def compare(na, nb, xa, xb):
    a, b = xa/na, xb/nb
    p = (xa+xb)/(na+nb)
    se = sqrt(p*(1-p)*(1/na+1/nb))
    z = (b-a)/se if se else 0.
    err = Z*sqrt(a*(1-a)/na+b*(1-b)/nb)
    return dict(n_a=na,n_b=nb,events_a=xa,events_b=xb,rate_a=a,rate_b=b,
                diff_pp=100*(b-a),relative_pct=100*(b-a)/a if a else None,
                z=z,p=erfc(abs(z)/sqrt(2)),low_pp=100*(b-a-err),high_pp=100*(b-a+err))


def power(n,delta,rng,reps=REPEATS):
    # Fixed equal sizes for calibration, distinct from the Bernoulli split below.
    a = rng.binomial(n,.05,reps)/n
    b = rng.binomial(n,.05+delta,reps)/n
    pool = (a+b)/2
    rejected = np.abs(b-a)>Z*np.sqrt(pool*(1-pool)*2/n)
    return dict(n_per_arm=n,delta_pp=delta*100,repeats=reps,
                rejection_rate=rejected.mean(),mc_se=rejected.std()/sqrt(reps))


def paired_test(t):
    # McNemar chi-square, continuity correction, only discordant pairs contribute.
    x=t.only_left
    y=t.only_right
    if (x+y==0).any():
        raise ValueError('No discordant pairs')
    t=t.copy()
    t['chi2_cc']=(abs(x-y)-1).clip(lower=0)**2/(x+y)
    t['p']=t.chi2_cc.map(lambda q: erfc(sqrt(q/2)))
    t['p_bonf']=(t.p*len(t)).clip(upper=1)
    return t


def simulate(out, seed=SEED):
    out.mkdir(parents=True,exist_ok=True)
    def save(name,x):
        pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    rng,aa,ab,mc=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    # Each index represents one synthetic eligible user. Reuse assignment across two worlds.
    B = rng.random(N)<.5
    na,nb=int((~B).sum()),int(B.sum())
    ratios=[]
    for scenario,n in [('planned',nb),('drop_5pct_B',nb-round(.05*nb))]:
        chi,p=srm(na,n)
        ratios.append(dict(scenario=scenario,n_a=na,n_b=n,chi2=chi,p=p,stop=p<.001))
    save('sim_srm',ratios)
    if ratios[0]['stop']:
        raise ValueError('SRM alert. Inspect allocation before estimating effects.')
    rows=[]
    for label,d,r in [('AA',0.,aa),('AB',.005,ab)]:
        y=r.random(N)<(.05+B*d)
        rows.append(dict(scenario=label,seed=seed,assumed_diff_pp=d*100,
                         **compare(na,nb,int(y[~B].sum()),int(y[B].sum()))))
    save('sim_effects',rows)
    sizes=[8000,16000,plan(.05,.005),64000,plan(.05,.0025)]
    save('sim_power',[power(n,d,mc) for d in [0,.0025,.005] for n in sizes])
    save('sim_plan',[dict(baseline=.05,mde=d,n_per_arm=plan(.05,d),
                           min_enroll_days=max(7,ceil(2*plan(.05,d)/10000))) for d in [.005,.0025]])
    if (out/'paired_users.csv').exists():
        save('mcnemar',paired_test(pd.read_csv(out/'paired_users.csv')))
    return rows


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=root/'output' if (root/'src').exists() else root)
    parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args()
    print(pd.DataFrame(simulate(args.out,args.seed)).to_string(index=False))
