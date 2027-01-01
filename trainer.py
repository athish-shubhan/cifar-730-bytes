"""Train K seeds of a ternary net at once on the Mac GPU. Chooses on the last 5,000 training images only."""
import torch, torch.nn.functional as F, numpy as np, time, sys, json
sys.path.insert(0,'camilo')
from bytesize.data import load
dev='mps'
X,y=load('cifar10','train')
X=torch.tensor(X).permute(0,3,1,2).to(dev); y=torch.tensor(y).to(dev)
def tern(w,hard=False):
    s=w/w.abs().mean(tuple(range(2,w.ndim)),keepdim=True)
    t=s.round().clamp(-1,1)
    return t if hard else s+(t-s).detach()
class Net:
    """layers: (kind,out,stride); kind 'c' full 3x3, 's' separable (3x3 per channel times 1x1). rep tiles the input."""
    def __init__(s,layers,K,rep=1,seed=0,clip=1.5):
        torch.manual_seed(seed); s.L=layers;s.K=K;s.rep=rep;s.P=[];c=3*rep
        for k,o,_ in layers:
            if k=='c': s.P.append([torch.randn(K,o,c,3,3,device=dev)])
            else: s.P.append([torch.randn(K,c,3,3,device=dev),torch.randn(K,o,c,device=dev)])
            c=o
        for l in s.P:
            for p in l:p.requires_grad_()
        s.params=[p for l in s.P for p in l]
        s.nw=sum(p[0].numel() for p in s.params)
    def W(s,i,hard):
        q=[tern(p,hard) for p in s.P[i]]
        return q[0] if len(q)==1 else q[1][...,None,None]*q[0][:,None]
    def __call__(s,x,hard=False):
        K=s.K;n=len(x);x=x.repeat(1,s.rep,1,1).repeat(1,K,1,1)
        for i,(k,o,st) in enumerate(s.L):
            x=F.relu(x);H=x.shape[-1];z=x.view(n,K,-1)
            x=((z-z.mean(2,keepdim=True))/(z.std(2,keepdim=True,unbiased=False)+1e-3)).view(n,-1,H,H)
            w=s.W(i,hard);fan=w[0,0].numel()
            x=F.conv2d(x,w.flatten(0,1),stride=st,groups=K)/fan**.5
        return x.mean((2,3)).view(n,K,-1)*4
def evaluate(net,lo,hi,hard=True):
    r=[]
    with torch.no_grad():
        for a in range(lo,hi,500):
            x=X[a:min(a+500,hi)].float()/255;r.append(torch.stack([net(x,hard),net(x.flip(3),hard)]))
    r=torch.cat(r,1);t=y[lo:hi,None]
    return (r[0].argmax(2)==t).float().mean(0).cpu().numpy(),(r.sum(0).argmax(2)==t).float().mean(0).cpu().numpy()
def train(layers,K=4,rep=1,epochs=10,batch=250,lr=.1,seed=0,n=45000,wd=0,quiet=True):
    net=Net(layers,K,rep,seed);steps=epochs*(n//batch);opt=torch.optim.AdamW(net.params,lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=.15);t0=time.time()
    for e in range(epochs):
        o=torch.randperm(n,device=dev)
        for k in range(n//batch):
            i=o[k*batch:(k+1)*batch];x=X[i].float()/255
            if k%2:x=x.flip(3)
            out=net(x);loss=F.cross_entropy(out.reshape(-1,10),y[i].repeat_interleave(K))*K
            opt.zero_grad();loss.backward();opt.step();sch.step()
            with torch.no_grad():
                for p in net.params:p.clamp_(-1.5,1.5)
        if not quiet and e%5==4:print(e+1,evaluate(net,45000,50000)[0],round(time.time()-t0),flush=True)
    a,f=evaluate(net,45000,50000)
    print(json.dumps(dict(layers=layers,rep=rep,weights=net.nw,epochs=epochs,plain=[round(float(v)*100,2) for v in a],flip=[round(float(v)*100,2) for v in f],sec=round(time.time()-t0))),flush=True)
    return net,a,f
