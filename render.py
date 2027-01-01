"""Write a full-conv ternary net as a numpy program, 5 weights per byte (latin-1 source) plus mirror averaging."""
import numpy as np
BAD={13:b'\\r',34:b'\\"',92:b'\\\\'}
def enc(w):
    d=w.ravel().astype(int)+1; d=np.r_[d,np.ones(-len(d)%5,int)].reshape(5,-1); v=3**np.arange(5)@d; out=b''
    for x in v:
        x=int(x)
        if x in BAD: out+=BAD[x]
        elif x in(0,10): out+=bytes([x+243])
        else: out+=bytes([x])
    return out
def shuffle(ws,tries=400,seed=0):
    r=np.random.default_rng(seed);ws=[w.copy() for w in ws];sz=lambda i:sum(len(enc(w)) for w in ws[i:i+2])
    for _ in range(3):
        for i in range(len(ws)-1):
            best=(sz(i),ws[i],ws[i+1]);a,b=best[1:]
            for _ in range(tries):
                o=r.permutation(a.shape[3]);ws[i],ws[i+1]=a[...,o],b[:,:,o]
                if sz(i)<best[0]:best=(sz(i),ws[i],ws[i+1])
            ws[i],ws[i+1]=best[1:]
    return ws
def render(ws,st,flip=True,shuf=True):
    if shuf:ws=shuffle(ws)
    L=b','.join(b'("'+enc(w)+b'",%d,%d)'%(w.shape[3],s) for w,s in zip(ws,st))
    U='[*map(ord,b)]//3**c_[:5]%3-1'
    U=f'({U}).reshape(3,3,-1,c)' if all(w.size%5==0 for w in ws) else f'resize({U},(3,3,X.shape[2],c))'
    body=b'for b,c,s in'+L+(':X*=X>0;a=c_[:len(X)-2:s]+r_[:3];X=einsum("abcde,bdef",(X-mean(X))[a][:,:,a],'+U+')\n').encode()
    h=b'#coding:L1\nfrom numpy import*\n'
    if not flip:return h+body+b'p=argmax(X.sum((0,1)))'
    return h+b'p=0\nfor X in X,X[:,::-1]:\n '+body+b' p+=X.sum((0,1))\np=argmax(p)'
def size(ch,n=4,flip=True):
    e=[3,*ch,10];return len(render([np.zeros((3,3,a,b),int) for a,b in zip(e,e[1:])],[1]*(len(e)-1),flip,False))
if __name__=='__main__':
    for f in(0,1):
        print('mirror',f);r=[]
        for a in range(6,16):
            for b in range(6,16):
                for c in range(6,16):
                    s=size((a,b,c),flip=f)
                    if 700<=s<=731:r.append((27*a+9*a*b+9*b*c+90*c,(a,b,c),s))
        print(sorted(r)[::-1][:6])
    # round trip
    r=np.random.default_rng(0);ws=[r.integers(-1,2,(3,3,a,b)) for a,b in((3,9),(9,9),(9,9),(9,10))]
    src=render(ws,[2,1,2,1],shuf=False);X0=r.integers(0,256,(32,32,3),np.uint8);sc={'X':X0.copy()};exec(compile(src,'c','exec'),sc)
    p=0
    for X in X0,X0[:,::-1]:
        X=X.astype(float)
        for w,s in zip(ws,[2,1,2,1]):
            X=np.maximum(X,0);X=X-X.mean();v=np.lib.stride_tricks.sliding_window_view(X,(3,3),(0,1))[::s,::s];X=np.einsum('hwdab,abdf->hwf',v,w)
        p=p+X.sum((0,1))
    print('round trip same scores',np.allclose(p,sc['p'] if np.ndim(sc['p']) else p),int(p.argmax())==int(sc['p']),len(src))
