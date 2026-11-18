import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/tmp/claude-0/-home-claude/ba30744d-251b-51d9-89a7-b1286799c399/scratchpad/repo_main/data/processed/"
m=pd.read_csv(R+"metrics_summary.csv"); L=pd.read_csv(R+"latency_by_length.csv")
plt.rcParams.update({"font.size":7,"font.family":"serif","axes.linewidth":0.6,"pdf.fonttype":42})
C={"basic":("#0072B2","o","-"),"structured":("#D55E00","s","--")}
fig,(a,b)=plt.subplots(1,2,figsize=(3.5,1.95),gridspec_kw={"width_ratios":[1.15,1]})
names=[("accuracy","Acc."),("phishing_detection_rate","Recall"),("false_positive_rate","FPR")]
for i,c in enumerate(["basic","structured"]):
    s=m[(m.group=="classification")&(m.condition==c)].set_index("metric").loc[[n for n,_ in names]]
    y=s.value.values; e=np.vstack([y-s.ci_low.values,s.ci_high.values-y])
    a.errorbar(np.arange(3)+(i-.5)*.2,y,yerr=e,fmt=C[c][1],color=C[c][0],capsize=2,ms=3.5,lw=.9,label=c)
a.set_xticks(range(3)); a.set_xticklabels([l for _,l in names]); a.set_ylim(0,1); a.set_ylabel("Proportion (Wilson 95% CI)")
a.legend(frameon=False,loc="upper right",fontsize=6.5,handletextpad=.2); a.set_title("(a)",fontsize=7,pad=2)
for c in ["basic","structured"]:
    d=L[L.condition==c].sort_values("chars_median"); x=d.chars_median.values*(1.05 if c=="structured" else 1)
    y=d.latency_median_ms.values/1000; e=np.vstack([y-d.ci_low_ms.values/1000,d.ci_high_ms.values/1000-y])
    b.errorbar(x,y,yerr=e,marker=C[c][1],color=C[c][0],ls=C[c][2],capsize=2,ms=3.5,lw=.9)
b.set_xscale("log"); b.set_xticks([200,500,1000,2000]); b.set_xticklabels(["200","500","1k","2k"]); b.minorticks_off()
b.set_xlabel("Email length (chars)"); b.set_ylabel("Median latency (s)"); b.set_title("(b)",fontsize=7,pad=2)
for ax in (a,b):
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",lw=.3,alpha=.6)
fig.tight_layout(pad=.4,w_pad=.8); fig.savefig(R.replace("repo_main/data/processed/","")+"paper/figs/results.pdf")
