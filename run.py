"""Compute aggregate results for Tianchi 50893. No user identifiers are exported."""
from pathlib import Path
from math import sqrt, erfc, log, pi, log10
from statistics import NormalDist
import hashlib
import json
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PAIRS = [(2, 1), (3, 1), (3, 2)]
ID = "user_id"
G = "dmp_id"
KEY = ["dt", ID]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_file(folder, name, columns, meta):
    path = folder / name
    raw = pd.read_csv(path, header=None)
    check(raw.shape[1] == len(columns), f"{name}: unexpected field count")
    raw.columns = columns
    check(not raw.isna().any().any(), f"{name}: missing values")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    meta[name] = dict(rows=len(raw), users=int(raw[ID].nunique()), sha256=digest)
    return raw


def aggregate(frame, keys):
    return frame.groupby(keys, observed=True).label.agg(
        users="size", clicked="sum", rate="mean").reset_index()


def users(frame):
    return frame.groupby([G, ID], as_index=False, sort=False).label.max()


def slices(u):
    cross = u.duplicated(ID, keep=False)
    return {"all": u, "single": u[~cross], "multi": u[cross]}


def log_p(z):
    """log10 of two-sided normal p. Mills expansion beyond 26 sigma."""
    x = abs(z)
    if x < 26:
        return log10(erfc(x / sqrt(2)))
    k = 1 / x**2
    return (-x*x/2 + log(sqrt(2/pi)/x) + log(1-k+3*k*k-15*k**3))/log(10)


def pairwise(u, scope):
    """Large sample inference on user-level means, independent across users.
    For shared users use both group contributions before squaring.
    """
    series = {g: x.set_index(ID).label for g, x in u.groupby(G)}
    rows = []
    for a, b in PAIRS:
        x, y = series[a], series[b]
        pa, pb = x.mean(), y.mean()
        delta = pa - pb
        score = ((x-pa)/len(x)).sub((y-pb)/len(y), fill_value=0)
        se = sqrt((score**2).sum())
        check(se > 0 and pb > 0, "Zero variance or zero reference rate")
        z = delta/se
        # Each scope is a separate family of three. Only 'all' is primary.
        q = NormalDist().inv_cdf(1-.05/(2*len(PAIRS)))
        row = dict(scope=scope, comparison=f"G{a}-G{b}", shared=len(x)+len(y)-len(score),
                   gap_pp=100*delta, relative_pct=100*delta/pb, se_pp=100*se,
                   z_cluster=z, log10_p=log_p(z),
                   log10_p_bonf=min(0., log_p(z)+log10(len(PAIRS))),
                   low95_pp=100*(delta-1.959964*se), high95_pp=100*(delta+1.959964*se),
                   bonf_low_pp=100*(delta-q*se), bonf_high_pp=100*(delta+q*se))
        if scope == 'single':
            pool = (x.sum()+y.sum())/(len(x)+len(y))
            row['z_pooled'] = delta/sqrt(pool*(1-pool)*(1/len(x)+1/len(y)))
            row['log10_p_pooled'] = log_p(row['z_pooled'])
        rows.append(row)
    return pd.DataFrame(rows)


def day_changes(d):
    """Difference between period gaps, keeping covariance across groups AND periods."""
    t = d.groupby(["dt", G]).label
    scored = d[[ID,G,"dt"]].copy()
    scored["v"] = (d.label-t.transform("mean"))/t.transform("size")
    avg = t.mean().unstack()
    rows = []
    for a,b in PAIRS:
        part = scored[scored[G].isin([a,b])].copy()
        part.v *= np.where(part.dt==2,1,-1)*np.where(part[G]==a,1,-1)
        se = sqrt((part.groupby(ID).v.sum()**2).sum())
        gap = avg[a]-avg[b]
        delta = gap[2]-gap[1]
        rows.append([f"G{a}-G{b}",gap[1]*100,gap[2]*100,delta*100,
                     (delta-1.96*se)*100,(delta+1.96*se)*100])
    return pd.DataFrame(rows,columns=["comparison","dt1_pp","dt2_pp","change_pp","low95_pp","high95_pp"])


def paired_summary(u):
    table = []
    labels = {g: x.set_index('user_id').label for g, x in u.groupby('dmp_id')}
    for a, b in [(2,1),(3,1),(3,2)]:
        left, right = labels[a].align(labels[b], join='inner')
        n = len(left)
        only_a = int((left > right).sum())
        only_b = int((left < right).sum())
        both = int(((left == 1) & (right == 1)).sum())
        neither = int(((left == 0) & (right == 0)).sum())
        if only_a + only_b + both + neither != n:
            raise ValueError("Paired counts differ from shared users")
        table.append([f'G{a}-G{b}',n,only_a,only_b,both,neither,
                      100*(only_a-only_b)/n if n else None])
    return pd.DataFrame(table, columns=['comparison','shared','only_left','only_right',
                                        'both_clicked','neither_clicked','gap_pp'])


def process(folder, out, sql=False):
    out.mkdir(exist_ok=True, parents=True)
    meta = {}
    def save(name, frame):
        frame.to_csv(out/(name+".csv"), index=False, float_format="%.11g")
    d = read_file(folder,"effect_tb.csv",["dt",ID,"label",G],meta)
    check(set(d.dt)=={1,2} and set(d[G])=={1,2,3} and set(d.label)=={0,1}, "Unexpected codes")
    check(not d.duplicated(KEY+[G]).any(), "Duplicate dt, user_id, dmp_id")
    u = users(d)
    save("paired_users", paired_summary(u))
    parts = slices(u)
    counts = u.groupby(ID).size().value_counts().sort_index()
    save("memberships",counts.rename_axis("distinct_groups").reset_index(name="users"))
    meta["cross_users"] = int(parts["multi"][ID].nunique())
    meta["within_dt_cross_users"] = int(d.loc[d.duplicated(KEY,False),ID].nunique())
    meta["discard_dt_duplicates"] = int(d.duplicated([ID,"label",G]).sum())
    meta["user_groups"] = len(u)
    meta["both_periods"] = int(d.drop_duplicates(KEY).duplicated(ID).sum())
    save("first_record",aggregate(d.sort_values("dt").drop_duplicates([ID,G]),G))
    metrics = pd.concat([aggregate(frame,G).assign(scope=k) for k,frame in parts.items()])
    save("segments",metrics)
    save("comparisons",pd.concat([pairwise(frame,k) for k,frame in parts.items()]))
    wide = {k: aggregate(v,G).set_index(G) for k,v in parts.items()}
    full, one, many = wide.values()
    for c in ["users","clicked"]:
        check((full[c]==one[c]+many[c]).all(), "Partition mismatch")
    w = many.users/full.users
    uplift = w*(one.rate-many.rate)
    check(np.allclose(one.rate-full.rate,uplift), "Weighted mean identity")
    save("composition",pd.DataFrame(dict(multi_share=w,removed_click_share=many.clicked/full.clicked,
         exclusion_change_pp=100*uplift)).reset_index())
    save("periods",aggregate(d,["dt",G]))
    save("gap_changes",day_changes(d))
    # Counterfactual descriptive reweighting: same weights for both periods.
    by = d.groupby([G,"dt"]).label.mean().unstack()
    save("balanced_periods",by.mean(axis=1).rename("equal_weight_rate").reset_index())
    # Symmetric (Kitagawa) decomposition of A-B in each slice.
    split = d.assign(multi=d[ID].isin(parts['multi'][ID]))
    strata = aggregate(split,["dt",G,"multi"])
    strata["weight"] = strata.users / strata.groupby(["dt",G]).users.transform("sum")
    save("period_mix",strata)
    decomp = []
    idx = strata.set_index(["dt",G,"multi"])
    for dt in (1,2):
        for a,b in PAIRS:
            x,y = idx.loc[(dt,a), :],idx.loc[(dt,b), :]
            mix = ((x.weight-y.weight)*(x.rate+y.rate)/2).sum()
            within = ((x.rate-y.rate)*(x.weight+y.weight)/2).sum()
            gap = by.loc[a,dt]-by.loc[b,dt]
            check(np.isclose(gap,mix+within),"Decomposition mismatch")
            decomp.append([dt,f"G{a}-G{b}",100*gap,100*mix,100*within])
    save("mix_decomposition",pd.DataFrame(decomp, columns=["dt","comparison","gap_pp","mix_pp","within_pp"]))
    # Explicit example for a future two-arm experiment; not a historical power calculation.
    design = []
    for base, mde in [(0.05,0.005),(0.05,0.0025)]:
        target = base+mde
        mid = (base+target)/2
        n = (NormalDist().inv_cdf(.975)*sqrt(2*mid*(1-mid))+
             NormalDist().inv_cdf(.8)*sqrt(base*(1-base)+target*(1-target)))**2 / mde**2
        design.append([base,mde,int(np.ceil(n))])
    save("planning_example",pd.DataFrame(design,columns=["baseline","mde","n_per_arm"]))
    save("periods_single",aggregate(d[~d[ID].isin(parts["multi"][ID])],["dt",G]))
    if sql:
        with sqlite3.connect(":memory:") as con:
            d.to_sql("effect",con,index=False,chunksize=50000)
            q = (ROOT/"metrics.sql").read_text(encoding="utf-8")
            validated = pd.read_sql_query(q,con).set_index(G)
            check(np.allclose(validated[["users","clicked","rate"]],full[["users","clicked","rate"]]),"SQL mismatch")
            save("sql_check",validated.reset_index())
    # Treat the first seed column as a candidate key only, not a verified date.
    s = read_file(folder,"seed_cand_tb.csv",["dt",ID,"role"],meta)
    check(set(s.role)=={"seed","cand"} and not s.duplicated().any(), "Unexpected role or duplicate")
    save("roles_raw",s.groupby(["dt","role"]).size().reset_index(name="rows"))
    dual = s.duplicated(KEY,False)
    meta["dual_keys"] = int(dual.sum()//2)
    s.loc[dual,"role"]="both"
    s = s.drop_duplicates(KEY)
    m = d.merge(s,on=KEY,how="left",validate="many_to_one")
    check(len(m)==len(d),"Join inflated")
    m["role"] = m.role.fillna("missing")
    save("roles",aggregate(m,["dt",G,"role"]))
    meta["matched_rows"]=int(m.role.ne("missing").sum())
    meta["dual_rows"]=int(m.role.eq("both").sum())
    meta["dual_clicks"]=int(m.loc[m.role.eq("both"),"label"].sum())
    # If rows matching both labels were joined unfiltered, each would enter twice.
    dup = m[m.role.eq("both")]
    scenario = {"base":m, "naive":pd.concat([m,dup]), "cand_only":m[m.role.eq("cand")]}
    save("join_impact",pd.concat([aggregate(v,G).rename(columns={"users":"records","clicked":"positive_records"}).assign(scope=k) for k,v in scenario.items()]))
    save("cand_only",aggregate(users(scenario["cand_only"]),G))
    del s,m,scenario,dup
    e = read_file(folder,"emb_tb_2.csv",[ID,"vec"],meta)
    check(e[ID].is_unique, "Embedding ID not unique")
    vec = e.vec.str.split(",",expand=True).to_numpy(dtype=float)
    check(np.isfinite(vec).all(),"Invalid embedding")
    meta["dimensions"]=int(vec.shape[1])
    meta["vectors_matched"]=int(e[ID].isin(u[ID]).sum())
    meta["matched_vector_id_extremes"]=int(((e[ID].isin(u[ID])) & ((e[ID]<200000)|(e[ID]>5800000))).sum())
    save("embedding_coverage",aggregate(u.assign(has_vector=u[ID].isin(e[ID])),[G,"has_vector"]))
    (out/"audit.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("Checks passed. Aggregates:",out)

"""Rebuild figures from aggregate tables. Set CJK_FONT to a Chinese font if needed."""
from pathlib import Path
import os
import pandas as pd
from PIL import Image, ImageFont, ImageDraw

NAVY, TEAL, GOLD = "#203F63", "#087969", "#BA4B24"
COLORS = [NAVY, GOLD, TEAL]
LIGHT = "#E1E9EE"


def render(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    fonts = [os.getenv("CJK_FONT",""),"/System/Library/Fonts/STHeiti Medium.ttc",
             "C:/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]
    font = next((f for f in fonts if Path(f).is_file()),None)
    if not font:
        raise RuntimeError("Set CJK_FONT to a Chinese .ttf, .otf or .ttc file")
    def txt(x,y,text,size=35,color=NAVY,anchor="lm"):
        draw.text((x,y),text,font=ImageFont.truetype(font,size),fill=color,anchor=anchor)
    def base(head):
        nonlocal canvas,draw
        canvas=Image.new("RGB",(1800,620),"#F4F8FA")
        draw=ImageDraw.Draw(canvas)
        txt(55,57,head,41)
    def load(name):
        return pd.read_csv(folder/(name+".csv"))
    def finish(name):
        canvas.save(dest/(name+".png"))
    def hbars(name,head,labels,values,scale,colors=COLORS,unit="%",decimals=3):
        base(head)
        for i,(label,value,color) in enumerate(zip(labels,values,colors)):
            y=180+i*160
            txt(55,y,label,37)
            x=385+1100*value/scale
            draw.rectangle((385,y-30,1485,y+30),LIGHT)
            draw.rectangle((385,y-30,x,y+30),color)
            txt(x+22,y,f"{value:.{decimals}f}"+unit,37,color)
        finish(name)
    canvas=draw=None
    labs=['第 1 组','第 2 组','第 3 组']
    def sheet(height):
        nonlocal canvas, draw
        canvas = Image.new("RGB", (1800,height), "white")
        draw = ImageDraw.Draw(canvas)
    def line(x,y,xx,yy,col="#DAE3ED",w=3):
        draw.line((x,y,xx,yy),fill=col,width=w)
    def bar(x,y,length,c,h=23):
        draw.rectangle((x,y-h,x+length,y+h),fill=c)
    def key(x,y,c,s):
        bar(x,y,29,c,14)
        txt(x+47,y,s,36)
    ink,blue,gray,gold = "#152E4C","#2159B0","#738CA8","#A7451E"
    labels = ['第 1 组','第 2 组','第 3 组']
    colors = [gray, gold, blue]
    sheet(555)
    m=load("segments").query("scope=='all'")
    txt(240,49,'点击人数（人）',40,ink)
    txt(1060,49,'点击用户占比',40,ink)
    line(0,102,1800,102)
    line(962,23,962,530)
    for i,r in enumerate(m.itertuples()):
        y=183+143*i
        txt(16,y,labels[i],43,ink)
        for x,v,s in [(240,r.clicked/m.clicked.max()*515,f'{r.clicked:,}'),(1060,r.rate/m.rate.max()*510,f'{r.rate:.3%}')]:
            bar(x,y,v,colors[i],28)
            txt(x+v+27,y,s,40,ink)
    finish('01_overview')

    sheet(442)
    key(210,37,blue,"只在本组出现")
    key(920,37,"#D8E4F3","还在其他组出现")
    for i,r in enumerate(load("composition").itertuples()):
        y=144+116*i
        x=210+1550*(1-r.multi_share)
        txt(14,y,labels[i],41,ink)
        bar(210,y,x-210,blue,38)
        bar(x,y,1760-x,"#D8E4F3",38)
        txt(242,y,f'{1-r.multi_share:.2%}',38,"white")
        txt(1756,y,f'{r.multi_share:.2%}',32,ink,"rm")
    finish("02_overlap")

    m=load("segments").pivot(index='dmp_id',columns='scope',values='rate')
    sheet(493)
    key(215,36,gray,'跨组用户')
    key(900,36,blue,'单组用户')
    for i,(_,r) in enumerate(m.iterrows()):
        y=136+135*i
        txt(16,y,labels[i],41,ink)
        for j,(v,c) in enumerate([(r.multi,gray),(r.single,blue)]):
            x=1250*v/.032
            bar(210,y-26+52*j,x,c,17)
            txt(232+x,y-26+52*j,f'{v:.3%}',36,ink)
    finish('03_segments')

    sheet(690)
    p=load("periods").pivot(index='dmp_id',columns='dt',values='rate')
    for x,t in [(590,'dt = 1'),(1200,'dt = 2')]:
        txt(x,42,t,42,ink,"mm")
        line(x,100,x,645)
    for i,(_,row) in enumerate(p.iterrows()):
        a,b=[772-row[k]*21700 for k in [1,2]]
        c=colors[i]
        line(590,a,1200,b,c,10)
        for x,y in [(590,a),(1200,b)]:
            draw.ellipse((x-17,y-17,x+17,y+17),fill=c)
        txt(43,a,labels[i],43,c)
        txt(536,a,f'{row[1]:.3%}',43,c,"rm")
        dy=[0,25,-8][i]
        line(1220,b,1260,b+dy,c,3)
        txt(1280,b+dy,f'{row[2]:.3%}',43,c)
        txt(1550,b+dy,labels[i],43,c)
    finish("04_periods")

    sheet(465)
    for v in [0,.3,.6,.9,1.2,1.5]:
        x=279+714*v
        line(x,24,x,362)
        txt(x,416,str(v),35,ink,'mm')
    for i,r in enumerate(load("comparisons").query("scope=='all'").itertuples()):
        y=78+116*i
        txt(7,y,r.comparison.replace('-',' − '),39,ink)
        x=279+714*r.gap_pp
        line(279+714*r.bonf_low_pp,y,279+714*r.bonf_high_pp,y,blue,10)
        draw.ellipse((x-15,y-15,x+15,y+15),fill=ink)
        txt(1410,y,f'[{r.bonf_low_pp:.3f}, {r.bonf_high_pp:.3f}]',37,ink)
    finish("05_intervals")

    sheet(533)
    v=load("period_mix").query('dt==2 and dmp_id!=3')
    a=v.pivot(index='dmp_id',columns='multi',values='rate')
    w=v[v.multi].weight.mean()
    for x,lab in [(5,'用户范围'),(475,'第 1 组'),(820,'第 2 组'),(1180,'第 2 组减第 1 组（百分点）')]:
        txt(x,43,lab,36,ink)
    line(0,94,1800,94)
    line(1410,108,1410,516)
    for i,(lab,rs) in enumerate([('单组用户',a[False]),('跨组用户',a[True]),('按实际构成合计',p[2]),('按同一构成加权',a[True]*w+a[False]*(1-w))]):
        y=151+i*103
        if i==2: line(0,y-53,1800,y-53)
        txt(5,y,lab,40,ink)
        txt(475,y,f'{rs[1]:.4%}',40,ink)
        txt(820,y,f'{rs[2]:.4%}',40,ink)
        gap=(rs[2]-rs[1])*100
        end=1410+gap*412
        col=blue if gap>0 else gold
        bar(min(1410,end),y,abs(gap)*412,col,21)
        txt(end+(16 if gap>0 else -16),y,f'{gap:+.4f}',36,col,'lm' if gap>0 else 'rm')
    finish("06_reversal")

    v=load("embedding_coverage")
    ratio=v[v.has_vector].set_index("dmp_id").users/v.groupby("dmp_id").users.sum()
    hbars("07_vectors","向量表覆盖的用户占各组用户比例",labs,ratio*100,2,decimals=2)

    sheet(450)
    key(240,38,blue,"仅左侧组有点击")
    key(1000,38,gray,"仅右侧组有点击")
    for i,r in enumerate(load("paired_users").itertuples()):
        y=147+i*121
        txt(7,y,r.comparison.replace('G','').replace('-',' 组与 ')+' 组',35,ink)
        for x,v,c in [(255,r.only_left,blue),(1030,r.only_right,gray)]:
            bar(x,y,v*.46,c,24)
            txt(x+v*.46+24,y,f'{v:,}',39,ink)
    finish('08_paired')


    # Simulated scenarios only. Use actual numeric sample sizes on the x axis.
    sheet(700)
    table = load('sim_power')
    key(160,38,blue,"+0.50 个百分点")
    key(745,38,gold,"+0.25 个百分点")
    key(1350,38,gray,"无差异")
    for pct in [0,20,40,60,80,100]:
        yy=563-4.4*pct
        line(139,yy,1722,yy,"#9AACBE" if pct==80 else "#DAE3ED",4 if pct==80 else 2)
        txt(121,yy,str(pct)+'%',33,ink,'rm')
    for n in [8000,31234,64000,122124]:
        txt(140+1550*n/122124,610,f'{n:,}',34,ink,'mm')
    txt(924,670,'每组人数（模拟）',37,ink,'mm')
    for effect,col in [(0,gray),(.25,gold),(.5,blue)]:
        points=[]
        for row in table[table.delta_pp==effect].itertuples():
            px=140+1550*row.n_per_arm/122124
            py=563-440*row.rejection_rate
            points.append((px,py))
            draw.ellipse((px-10,py-10,px+10,py+10),fill=col)
        draw.line(points,fill=col,width=7)
    finish('09_power')
    sheet(475)
    def pos(z):
        return 1025+870*z
    for v in [-.6,-.4,-.2,0,.2,.4,.6]:
        x=pos(v)
        line(x,60,x,345,ink if v==0 else "#D7E2EB",5 if v==0 else 3)
        txt(x,388,f'{v:.1f}',36,ink,'mm')
    txt(1020,449,'模拟激活率差值（B 减 A，百分点）',36,ink,'mm')
    for j,row in enumerate(load('sim_effects').itertuples()):
        y=124+j*155
        col=[gray,blue][j]
        txt(14,y,["A/A 模拟","A/B 模拟"][j],44,ink)
        line(pos(row.low_pp),y,pos(row.high_pp),y,col,10)
        for x in [pos(row.low_pp),pos(row.high_pp)]:
            line(x,y-18,x,y+18,col,6)
        x=pos(row.diff_pp)
        draw.ellipse((x-16,y-16,x+16,y+16),fill=col)
        txt(x,y-51,f'{row.diff_pp:+.4f}',37,col,'mm')
    finish("10_sim_intervals")



from pathlib import Path
import argparse
from experiment import simulate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tianchi 50893: click analysis")
    p.add_argument("--data", type=Path, default=ROOT/"data")
    p.add_argument("--out", type=Path, default=ROOT/"output")
    p.add_argument("--sql", action="store_true", help="Also reconcile with in-memory SQLite")
    p.add_argument("--charts", action="store_true", help="Render figures with Pillow")
    a=p.parse_args()
    process(a.data,a.out,a.sql)
    simulate(a.out)
    if a.charts:
        render(a.out,ROOT/"figures" if a.out==ROOT/"output" else a.out/"figures")
