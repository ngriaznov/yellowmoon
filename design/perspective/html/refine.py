import numpy as np, sys, json
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
def load(p): return gaussian_filter(np.asarray(Image.open(p).convert('L'),float),1.0)
def refine(g,p,q,w=14,seed=0,sign=0):
    p=np.array(p,float);q=np.array(q,float);u=(q-p)/np.linalg.norm(q-p);n=np.array([-u[1],u[0]])
    ts=np.linspace(0,1,240);off=np.arange(-w,w+0.5,0.5)
    C=p[None,:]+ts[:,None]*(q-p)[None,:]
    P=C[:,None,:]+off[None,:,None]*n
    v=map_coordinates(g,[P[...,1],P[...,0]],order=1)
    d=np.gradient(v,axis=1); d= np.abs(d) if sign==0 else d*sign
    i=np.clip(d.argmax(1),1,len(off)-2); r=np.arange(len(ts))
    a,b,c=d[r,i-1],d[r,i],d[r,i+1]; den=a-2*b+c; s=np.where(den!=0,0.5*(a-c)/np.where(den==0,1,den),0)
    o=off[i]+0.5*np.clip(s,-1,1); str_=b
    L=ts*np.linalg.norm(q-p)
    rng=np.random.default_rng(seed);best=None
    for _ in range(3000):
        j,k=rng.choice(len(ts),2,replace=False)
        if abs(L[j]-L[k])<0.25*L[-1]: continue
        m=(o[k]-o[j])/(L[k]-L[j]);c0=o[j]-m*L[j]
        inl=np.abs(o-m*L-c0)<1.5
        sc=(inl*np.minimum(str_,np.percentile(str_,75))).sum()
        if best is None or sc>best[0]: best=(sc,inl)
    inl=best[1]; m,c0=np.polyfit(L[inl],o[inl],1,w=str_[inl])
    a=p+n*c0; b=q+n*(c0+m*L[-1])
    return a,b,inl.mean(),float(np.std(o[inl]-m*L[inl]-c0))
