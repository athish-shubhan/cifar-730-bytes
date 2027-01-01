"""Polish finished ternary nets: change single weights when it lowers the loss on TRAINING images (mirror-averaged scores)."""
from trainer import *
import pickle,random
from render import render
S=(2,1,2,1);K=16;N=12000
def fwd(P,x,K):
    n=len(x);r=0
    for v in(x,x.flip(3)):
        h=v.repeat(1,K,1,1)
        for w,s in zip(P,S):
            h=F.relu(h);H=h.shape[-1];z=h.view(n,K,-1)
            h=((z-z.mean(2,keepdim=True))/(z.std(2,keepdim=True,unbiased=False)+1e-3)).view(n,-1,H,H)
            h=F.conv2d(h,w.flatten(0,1),stride=s,groups=K)/w[0,0].numel()**.5
        r=r+h.mean((2,3)).view(n,K,-1)*2
    return r
def loss(P,idx,K):
    t=0
    with torch.no_grad():
        for i in idx.split(1000):t=t+F.cross_entropy(fwd(P,X[i].float()/255,K).permute(0,2,1),y[i][:,None].expand(-1,K),reduction='none').sum(0)
    return t/len(idx)
def held(P):
    with torch.no_grad():return np.mean(torch.cat([(fwd(P,X[a:a+500].float()/255,1)[:,0].argmax(1)==y[a:a+500]) for a in range(45000,50000,500)]).cpu().numpy())
def stack(ws,ch):
    """K copies of ws; copy k gets the changes in ch[k]: list of (layer,flat index,new value)."""
    P=[w[None].repeat(K,1,1,1,1).clone() for w in ws]
    for k,c in enumerate(ch):
        for l,j,v in c:P[l][k].view(-1)[j]=v
    return P
def polish(ws0,minutes,seed):
    random.seed(seed);torch.manual_seed(seed);ws=[torch.tensor(w).permute(3,2,0,1).float().contiguous().to(dev) for w in ws0]
    t0=time.time();h0=held([w[None] for w in ws]);best=(h0,[w.clone() for w in ws]);print('start held-out %.2f'%(h0*100),flush=True);acc=r=0;tabu={}
    while time.time()-t0<minutes*60:
        r+=1;idx=torch.randperm(45000,device=dev)[:N];G=[w[None].clone().requires_grad_() for w in ws]
        for i in idx[:5000].split(1000):F.cross_entropy(fwd(G,X[i].float()/255,1)[:,0],y[i]).backward()
        C=[]
        for l,(g,w) in enumerate(zip(G,ws)):
            g=g.grad.flatten().cpu().numpy();v=w.flatten().cpu().numpy()
            for j in range(len(v)):
                for n in(-1,0,1):
                    if n!=v[j] and abs(n-v[j])==1 and tabu.get((l,j,n),-99)<r-25:C.append((g[j]*(n-v[j]),l,j,n))
        C.sort();C=C[:60];random.shuffle(C);C=[c[1:] for c in C[:K-1]]
        for c in C:tabu[c]=r
        a=loss(stack(ws,[[]]+[[c] for c in C]),idx,K).cpu().numpy();good=sorted((a[k+1],c) for k,c in enumerate(C) if a[k+1]<a[0]-2e-4)
        if not good:continue
        sets=[[]]+[[c for _,c in good[:m]] for m in range(1,min(len(good),K-1)+1)]
        b=loss(stack(ws,sets+[[]]*(K-len(sets))),torch.randperm(45000,device=dev)[:N],K).cpu().numpy();m=int(b[:len(sets)].argmin())
        if m:
            for l,j,n in sets[m]:ws[l].view(-1)[j]=n
            acc+=m
        if r%15==0:
            h=held([w[None] for w in ws]);print(r,'changes',acc,'loss %.4f held-out %.2f'%(b[m],h*100),round(time.time()-t0),flush=True)
            if h>best[0]:best=(h,[w.clone() for w in ws])
    return best[0],[w.permute(2,3,1,0).cpu().numpy().astype(int) for w in best[1]]
if __name__=='__main__':
    c=sorted(pickle.load(open(sys.argv[2],'rb')),key=lambda t:-t[0])[:1];out=[]
    for f,ch,seed,k,ws in c:
        h,w=polish(ws,float(sys.argv[1]),k+100);s=render(w,S);out.append((h,ch,seed,k,w));pickle.dump(out,open(sys.argv[3],'wb'));print('BEST',ch,'held-out %.2f'%(h*100),len(s),'bytes',flush=True)
