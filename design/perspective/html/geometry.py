import numpy as np, itertools
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def focal(W,H,f35): return f35*np.hypot(W,H)/43.27
def solve(lines,W,H,f35,lam=1e-6):
    """lines: (kind 'v'|'l', p, q) in pixels of the W x H canvas. returns (vertical, horizontal, roll) in degrees"""
    f=focal(W,H,f35); c=np.array([W/2,H/2])
    N=[]
    for k,p,q in lines:
        n=np.cross([*((np.array(p)-c)/f),1],[*((np.array(q)-c)/f),1]); N.append((k,n/np.linalg.norm(n)))
    def res(x):
        R=Rz(x[2])@Rx(x[0])@Ry(x[1])
        return np.array([(R@n)[1 if k=='v' else 0] for k,n in N]+[np.sqrt(lam)*v for v in x])
    nv=sum(k=='v' for k,_ in N); nl=len(N)-nv
    free=[0,1,2] if nv and nl and len(N)>1 else ([2] if len(N)==1 else ([0,2] if nv else [1,2]))
    x=np.zeros(3); mu=1e-3
    for _ in range(100):
        r=res(x); J=np.stack([(res(x+1e-6*e)-res(x-1e-6*e))/2e-6 for e in np.eye(3)[free]],1)
        d=np.zeros(3); d[free]=np.linalg.solve(J.T@J+mu*np.eye(len(free)),-J.T@r)
        if np.sum(res(x+d)**2)<np.sum(r**2): x=x+d; mu=max(mu/10,1e-9)
        else: mu*=10
    return np.degrees(x)
def Kmat(W,H,f): return np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])
class Corr:
    """photo pixel -> corrected canvas pixel: A . straighten . K Rx(a v) Ry(a h) K^-1, about the centre"""
    def __init__(s,W,H,f35,v=0,h=0,roll=0,amount=100,aspect=0):
        f=focal(W,H,f35); K=Kmat(W,H,f); Ki=np.linalg.inv(K); a=amount/100
        T=np.array([[1,0,W/2],[0,1,H/2],[0,0,1.]]); Ti=np.linalg.inv(T)
        A=np.diag([2**(-aspect/100),2**(aspect/100),1])
        P=K@Rx(np.radians(a*v))@Ry(np.radians(a*h))@Ki
        s.M=T@A@Rz(np.radians(roll))@Ti@P; s.W,s.H=W,H
        cs=[(0,0),(W,0),(W,H),(0,H)]
        s.w=[(s.M@[*p,1])[2]/(s.M@[W/2,H/2,1])[2] for p in cs]
        s.quad=np.array([s.fwd(p) for p in cs])
        lo,hi=s.quad.min(0),s.quad.max(0); mid=(lo+hi)/2
        s.g=max(1.0,(hi-lo)[0]/W,(hi-lo)[1]/H)
        if abs(v*a)+abs(h*a)+abs(roll)+abs(aspect)<1e-9: s.g,mid=1.0,np.array([W/2,H/2])
        s.cw,s.ch=s.g*W,s.g*H; s.origin=mid-np.array([s.cw,s.ch])/2
    def fwd(s,p): v=s.M@[p[0],p[1],1]; return v[:2]/v[2]
    def canvas(s,p): return s.fwd(p)-s.origin            # crop-canvas pixels
    def canvas_frac(s,p): return s.canvas(p)/[s.cw,s.ch]
    def outline(s): return s.quad-s.origin
    def largest(s,ratio):
        """largest frame of pixel ratio (w/h) inside the outline and the canvas: (x,y,w,h) in crop-canvas pixels"""
        q=s.outline(); m=q.mean(0); E=[]
        for i in range(4):
            p,r=q[i],q[(i+1)%4]; n=np.array([-(r-p)[1],(r-p)[0]]); n=n/np.linalg.norm(n)
            if n@(m-p)<0: n=-n
            E.append((n,n@p+2.0))
        best=None
        G=[[n[0],n[1],-(abs(n[0])*ratio+abs(n[1]))/2] for n,b in E]; B=[b for n,b in E]
        for tri in itertools.combinations(range(4),3):
            M=np.array([G[i] for i in tri])
            if abs(np.linalg.det(M))<1e-9: continue
            x=np.linalg.solve(M,[B[i] for i in tri])
            if x[2]>0 and all(np.dot(G[i],x)>=B[i]-1e-6 for i in range(4)) and (best is None or x[2]>best[2]): best=x
        cx,cy,h=best; return (cx-ratio*h/2,cy-h/2,ratio*h,h)
    def warp(s,img,out_long,fill=(15,15,16)):
        """the crop canvas, out_long pixels on the long side, the paper colour outside the photo, as the viewport draws it"""
        from scipy.ndimage import map_coordinates
        a=np.asarray(img,np.float32); ih,iw=a.shape[:2]
        k=out_long/max(s.cw,s.ch); ow,oh=int(round(s.cw*k)),int(round(s.ch*k))
        Mi=np.linalg.inv(s.M); acc=np.zeros((oh,ow,3),np.float32)
        for dx,dy in ((.25,.25),(.75,.25),(.25,.75),(.75,.75)):
            X,Y=np.meshgrid((np.arange(ow)+dx)/k+s.origin[0],(np.arange(oh)+dy)/k+s.origin[1])
            d=Mi[2,0]*X+Mi[2,1]*Y+Mi[2,2]
            x=(Mi[0,0]*X+Mi[0,1]*Y+Mi[0,2])/d; y=(Mi[1,0]*X+Mi[1,1]*Y+Mi[1,2])/d
            sx,sy=iw/s.W,ih/s.H
            inside=(x>=0)&(x<=s.W)&(y>=0)&(y<=s.H)
            for c in range(3):
                acc[...,c]+=np.where(inside,map_coordinates(a[...,c],[y*sy-.5,x*sx-.5],order=1,mode='nearest'),fill[c])
        return np.clip(acc/4+.5,0,255).astype(np.uint8)
def deviation(c,kind,p,q):
    d=c.canvas(q)-c.canvas(p); a=np.degrees(np.arctan2(d[0],d[1]) if kind=='v' else np.arctan2(d[1],d[0])); return (a+90)%180-90

def resolve_roll(lines,W,H,f35,v,h):
    """Straighten solved again for the lines with the two angles held (an angle stopped at its limit): least squares, degrees."""
    f=focal(W,H,f35); C=np.array([W/2,H/2]); N=[]
    for k,p,q in lines:
        n=np.cross([*((np.array(p)-C)/f),1],[*((np.array(q)-C)/f),1]); N.append((k,n/np.linalg.norm(n)))
    R=Rx(np.radians(v))@Ry(np.radians(h))
    t=np.linspace(-30,30,6001)
    cost=[sum((Rz(a)@R@n)[1 if k=='v' else 0]**2 for k,n in N) for a in np.radians(t)]
    return float(t[int(np.argmin(cost))])
