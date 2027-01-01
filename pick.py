"""Write the best candidates as programs, check their size, and score them as written on HELD-OUT training images only."""
import sys,pickle;sys.path.insert(0,'camilo')
from render import render
from bytesize.evaluate import predict
from bytesize.data import load
if __name__=='__main__':
    X,y=load('cifar10','train');X,y=X[-5000:],y[-5000:]
    for f,ch,seed,k,ws in sorted(pickle.load(open(sys.argv[1],'rb')),key=lambda t:-t[0])[:5]:
        s=render(ws,[2,1,2,1]);acc=(predict(s,X,6)==y).mean();n=f'out/{len(s)}_{"-".join(map(str,ch))}_s{seed}_{k}.py';open(n,'wb').write(s)
        print(len(s),'bytes held-out as written %.2f%%'%(acc*100),'trainer %.2f%%'%(f*100),n,flush=True)
