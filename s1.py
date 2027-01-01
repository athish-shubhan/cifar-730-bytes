from trainer import *
S=(2,1,2,1)
def c(*ch,s=S):return [('c',o,t) for o,t in zip((*ch,10),s)]
for ch in((8,8,8),(7,8,10),(9,10,7),(7,9,9),(12,7,8)):train(c(*ch),K=6,epochs=12)
# separable, about the same weight budget minus ~40 bytes of extra code
for w in(16,20):train([('s',w,2),('s',w,1),('s',w,2),('s',w,1),('s',10,1)],K=4,rep=5,epochs=12)
