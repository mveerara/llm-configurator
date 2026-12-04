import numpy as np, pandas as pd, json
from scipy.linalg import svd, eigh, subspace_angles
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="/tmp/te"; M=["parent_en","parent_ta","child_avg","child_guided","child_random"]
P={m:pd.read_csv(f"{D}/{m}_propagation.csv",index_col=0).values for m in M}
S={m:pd.read_csv(f"{D}/{m}_sensitivity.csv").S_core.values for m in M}
out={}
for m,A in P.items():
    U,s,Vt=svd(A)
    p=s**2/np.sum(s**2); erank=np.exp(-(p*np.log(p+1e-30)).sum())
    # impulse response: drift downstream of each probe, normalised to its value one layer after the probe
    decay=[]
    for k in range(22):
        r=A[k,k+1:]; r=r/r[0]; j=np.arange(len(r))
        good=r>0
        b=np.polyfit(j[good],np.log(r[good]),1)[0]; decay.append(b)
    # layer affinity: cosine similarity of each layer's incoming-drift column profile -> spectral clustering
    C=A/np.linalg.norm(A,axis=0,keepdims=True).clip(1e-30)
    W=np.clip(C.T@C,0,None); d=W.sum(1); L=np.eye(24)-W/np.sqrt(np.outer(d,d))
    ev,evec=eigh(L); fied=evec[:,1]
    out[m]=dict(s=s,share1=p[0],share2=p[1],erank=erank,u1=U[:,0],v1=Vt[0],decay=np.array(decay),fiedler=fied,gap=ev[2]-ev[1],ev=ev[:6])
def mode_cos(a,b): return abs(np.dot(a,b))/np.linalg.norm(a)/np.linalg.norm(b)
print("model          top-mode share  2nd   effective rank  sv1(x1e-3)")
for m in M:
    o=out[m]; print(f"{m:<14} {o['share1']:.3f}          {o['share2']:.3f}  {o['erank']:.2f}           {o['s'][0]*1e3:.3f}")
print("\nTop mode similarity to parents (|cos| of input-side mode u1; output-side v1):")
for m in M[2:]:
    print(m, "u1 vs EN %.3f vs TA %.3f | v1 vs EN %.3f vs TA %.3f"%(mode_cos(out[m]['u1'],out['parent_en']['u1']),mode_cos(out[m]['u1'],out['parent_ta']['u1']),mode_cos(out[m]['v1'],out['parent_en']['v1']),mode_cos(out[m]['v1'],out['parent_ta']['v1'])))
print("\nSubspace angle (top-3 modes, degrees) child vs parents:")
for m in M[2:]:
    a=lambda x:np.degrees(subspace_angles(np.linalg.svd(P[m])[0][:,:3],np.linalg.svd(P[x])[0][:,:3])).max()
    print(m, "vs EN %.1f  vs TA %.1f"%(a("parent_en"),a("parent_ta")), " (EN vs TA %.1f)"%np.degrees(subspace_angles(np.linalg.svd(P['parent_en'])[0][:,:3],np.linalg.svd(P['parent_ta'])[0][:,:3])).max())
print("\nImpulse response decay per layer downstream (log-slope; more negative = disturbance fades faster)")
print("probe layer:", " ".join(f"{k+1:>6}" for k in range(0,22,3)))
for m in M: print(f"{m:<14}", " ".join(f"{out[m]['decay'][k]:6.3f}" for k in range(0,22,3)))
print("mean decay layers 1-12 vs 13-22:")
for m in M: print(f"  {m:<14} {out[m]['decay'][:12].mean():.4f}  {out[m]['decay'][12:].mean():.4f}")
print("\nSpectral clustering of layers (sign of Fiedler vector) -> two groups:")
for m in M:
    f=out[m]['fiedler']; g=(f>0).astype(int)
    if g[0]==1: g=1-g
    print(f"  {m:<14}", "".join(str(x) for x in g), " eigengap %.3f"%out[m]['gap'])
json.dump({m:{k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in out[m].items()} for m in M},open("spectral_results.json","w"))
fig,ax=plt.subplots(1,3,figsize=(17,4.6))
cols=dict(parent_en="#2a6fdb",parent_ta="#d9822b",child_avg="#7d5ba6",child_guided="#2e9e5b",child_random="#c0392b")
for m in M:
    ax[0].semilogy(range(1,25),out[m]['s']/out[m]['s'].sum(),"o-",ms=3,color=cols[m],label=m)
    ax[1].plot(range(1,23),out[m]['decay'],"o-",ms=3,color=cols[m],label=m)
    ax[2].plot(range(1,25),np.abs(out[m]['u1']),"o-",ms=3,color=cols[m],label=m)
ax[0].set_title("Singular value spectrum of the propagation matrix"); ax[0].set_xlabel("mode"); ax[0].set_ylabel("share of total")
ax[1].set_title("How fast a disturbance fades downstream"); ax[1].set_xlabel("probed layer"); ax[1].set_ylabel("log-slope per layer")
ax[2].set_title("Top mode: which layers excite it"); ax[2].set_xlabel("probed layer"); ax[2].set_ylabel("|weight|")
for a in ax: a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("spectral_ta_en.png",dpi=140)
