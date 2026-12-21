import sys, zipfile, pickle, numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

src, out = sys.argv[1], sys.argv[2]
zf = zipfile.ZipFile(src); prefix = zf.namelist()[0].split('/')[0]
DT = {'FloatStorage': np.float32, 'LongStorage': np.int64}
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == '_rebuild_tensor_v2':
            def rb(storage, offset, size, stride, *a):
                arr = storage
                n = int(np.prod(size)) if size else 1
                return np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=[s*arr.itemsize for s in stride]).copy() if size else arr[offset:offset+1].reshape(())
            return rb
        if name == 'OrderedDict':
            import collections; return collections.OrderedDict
        if mod == 'torch' and name.endswith('Storage'):
            return name
        raise Exception((mod, name))
    def persistent_load(self, pid):
        _, typ, key, loc, n = pid
        return np.frombuffer(zf.read(f'{prefix}/data/{key}'), dtype=DT[typ])
sd = U(zf.open(f'{prefix}/data.pkl')).load()
sd = {k: v for k, v in sd.items() if not k.endswith('num_batches_tracked')}
print('params before', sum(v.size for k,v in sd.items() if not ('running' in k)))

# move index conversion (8192 -> 1792)
files, ranks = "abcdefgh", "12345678"
old = []
for f1 in files:
  for r1 in ranks:
    for f2 in files:
      for r2 in ranks:
        old.append(f1+r1+f2+r2)
        if r2 in "18":
          for p in "qrbn": old.append(f1+r1+f2+r2+p)
oldi = {m:i for i,m in enumerate(old)}
KN=[(1,2),(2,1),(2,-1),(1,-2),(-1,-2),(-2,-1),(-2,1),(-1,2)]; QD=[(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]
sq=lambda f,r: "abcdefgh"[f]+str(r+1)
new=[]
for s in range(64):
  f,r=s%8,s//8; t=[]
  for df,dr in QD:
    for d in range(1,8):
      tf,tr=f+df*d,r+dr*d
      if not(0<=tf<8 and 0<=tr<8): break
      t.append(sq(tf,tr))
  for df,dr in KN:
    tf,tr=f+df,r+dr
    if 0<=tf<8 and 0<=tr<8: t.append(sq(tf,tr))
  new += [sq(f,r)+x for x in t]
assert len(new)==1792
rows=[oldi[m] for m in new]
if sd['policy_fc.3.weight'].shape[0]==8192:
  sd['policy_fc.3.weight']=sd['policy_fc.3.weight'][rows]; sd['policy_fc.3.bias']=sd['policy_fc.3.bias'][rows]
print('params after', sum(v.size for k,v in sd.items() if not ('running' in k)))
np.savez('weights.npz', **sd)
open('moves.txt','w').write(' '.join(new))

# fold BN into conv
def fold(conv, bn):
  W, b = sd[conv+'.weight'], sd[conv+'.bias']
  g, be, m, v = sd[bn+'.weight'], sd[bn+'.bias'], sd[bn+'.running_mean'], sd[bn+'.running_var']
  s = g/np.sqrt(v+1e-5)
  return (W*s[:,None,None,None]).astype(np.float32), ((b-m)*s+be).astype(np.float32)
nodes=[]; inits=[]
def init(name, arr): inits.append(numpy_helper.from_array(arr.astype(np.float32), name)); return name
def conv(x, name, W, b, pad):
  init(name+'_W', W); init(name+'_B', b)
  nodes.append(helper.make_node('Conv',[x,name+'_W',name+'_B'],[name],pads=[pad]*4,kernel_shape=list(W.shape[2:]))); return name
def relu(x, name): nodes.append(helper.make_node('Relu',[x],[name])); return name
x = relu(conv('input', 'c0', *fold('input_conv.0','input_conv.1'), 1), 'r0')
for i in range(6):
  p=f'residual_blocks.{i}'
  h = relu(conv(x, f'b{i}c1', *fold(p+'.conv1',p+'.bn1'),1), f'b{i}r1')
  h = conv(h, f'b{i}c2', *fold(p+'.conv2',p+'.bn2'),1)
  nodes.append(helper.make_node('Add',[h,x],[f'b{i}add']))
  x = relu(f'b{i}add', f'b{i}out')
x = relu(conv(x,'pc',*fold('policy_conv.0','policy_conv.1'),0),'pr')
init('shape', np.array([-1, 8192]).astype(np.int64)) ; inits[-1]=numpy_helper.from_array(np.array([-1,8192],dtype=np.int64),'shape')
nodes.append(helper.make_node('Reshape',[x,'shape'],['flat']))
init('fc1_W', sd['policy_fc.0.weight']); init('fc1_B', sd['policy_fc.0.bias'])
nodes.append(helper.make_node('Gemm',['flat','fc1_W','fc1_B'],['fc1'],transB=1))
relu('fc1','fc1r')
init('fc2_W', sd['policy_fc.3.weight']); init('fc2_B', sd['policy_fc.3.bias'])
nodes.append(helper.make_node('Gemm',['fc1r','fc2_W','fc2_B'],['logits'],transB=1))
g = helper.make_graph(nodes,'policy',[helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,16,8,8])],[helper.make_tensor_value_info('logits',TensorProto.FLOAT,[1,1792])],inits)
m = helper.make_model(g, opset_imports=[helper.make_opsetid('',13)]); m.ir_version=8
onnx.checker.check_model(m); onnx.save(m, out); print('saved', out)
