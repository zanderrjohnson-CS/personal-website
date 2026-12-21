import numpy as np, json, sys
sd=dict(np.load('weights.npz')); outdir=sys.argv[1]
def fold(conv,bn):
  W,b=sd[conv+'.weight'],sd[conv+'.bias']; g,be,m,v=[sd[bn+x] for x in ('.weight','.bias','.running_mean','.running_var')]
  s=g/np.sqrt(v+1e-5); return W*s[:,None,None,None], (b-m)*s+be
layers=[('c0',*fold('input_conv.0','input_conv.1'))]
for i in range(6):
  p=f'residual_blocks.{i}'; layers+= [(f'b{i}a',*fold(p+'.conv1',p+'.bn1')),(f'b{i}b',*fold(p+'.conv2',p+'.bn2'))]
layers.append(('pc',*fold('policy_conv.0','policy_conv.1')))
layers.append(('fc1',sd['policy_fc.0.weight'],sd['policy_fc.0.bias']))
layers.append(('fc2',sd['policy_fc.3.weight'],sd['policy_fc.3.bias']))
q=[];f=[];man=[];qo=0;fo=0
for name,W,b in layers:
  W2=W.reshape(W.shape[0],-1).astype(np.float32)
  sc=np.abs(W2).max(1)/127; sc[sc==0]=1
  Wq=np.clip(np.round(W2/sc[:,None]),-127,127).astype(np.int8)
  man.append(dict(name=name,out=int(W2.shape[0]),inp=int(W2.shape[1]),k=int(W.shape[2]) if W.ndim==4 else 0,q=qo,f=fo))
  q.append(Wq.tobytes()); qo+=Wq.size
  f.append(sc.astype(np.float32).tobytes()); f.append(b.astype(np.float32).tobytes()); fo+=2*W2.shape[0]
open(outdir+'/weights.i8','wb').write(b''.join(q)); open(outdir+'/scales.f32','wb').write(b''.join(f))
json.dump(dict(layers=man,moves=open('moves.txt').read().split(),params=int(sum(W.size+b.size for _,W,b in layers))),open(outdir+'/model.json','w'))
print(qo, fo)
