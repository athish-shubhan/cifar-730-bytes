from trainer import *
import pickle
S=(2,1,2,1);out=[]
for ch,seed in(((9,10,7),11),((12,7,8),12)):
    net,a,f=train([('c',o,t) for o,t in zip((*ch,10),S)],K=8,epochs=40,seed=seed)
    for k in range(8):
        ws=[tern(l[0],True)[k].detach().permute(2,3,1,0).cpu().numpy().astype(int) for l in net.P];out.append((float(f[k]),ch,seed,k,ws))
    pickle.dump(out,open('s2.pkl','wb'))
