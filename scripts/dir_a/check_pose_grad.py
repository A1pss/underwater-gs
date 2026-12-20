# T007：检查“变换高斯”与“移动相机”两种位姿修正的前向等价性与梯度（autograd 对有限差分）。在 uwgs-ws、external/water-splatting 下运行。
import sys, copy, torch
sys.path.insert(0,'/shares2/mingde/ip/src')
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.cameras.lie_groups import exp_map_SO3xR3
from uwgs_ns.pose_adj import attach_mixin
cfg=sorted(Path('/shares2/mingde/ip/outputs/T007/sotrue/turbid0_trial1/ws_gt/ns').rglob('config.yml'))[0]
_,pl,_,_=eval_setup(cfg,test_mode='test'); m=attach_mixin(pl.model.eval())
cam=pl.datamanager.eval_dataset.cameras[0:1].to(m.device)
d=torch.tensor([0.002,-0.001,0.0015,0.01,-0.005,0.008],device=m.device)
adj=exp_map_SO3xR3(d[None])
c2=copy.copy(cam); c2w=cam.camera_to_worlds
c2.camera_to_worlds=torch.cat([torch.bmm(adj[...,:3,:3],c2w[...,:3,:3]),c2w[...,:3,3:]+adj[...,:3,3:]],-1)
with torch.no_grad():
    a=m.get_outputs(c2)['rgb']; b=m.get_outputs_with_adj(cam,adj[0])['rgb']; o=m.get_outputs(cam)['rgb']
print('camera-moved vs gaussian-moved max|diff|',(a-b).abs().max().item(),' mean',(a-b).abs().mean().item(),' vs unmoved mean',(a-o).abs().mean().item())
# 梯度检查：有限差分
dd=torch.zeros(6,device=m.device,requires_grad=True); gt=a.detach()
def L(x): return (m.get_outputs_with_adj(cam,exp_map_SO3xR3(x[None])[0])['rgb']-gt).abs().mean()
l=L(dd); l.backward(); g=dd.grad.clone()
fd=[]
for i in range(6):
    e=torch.zeros(6,device=m.device); e[i]=1e-3
    with torch.no_grad(): fd.append(((L(e)-L(-e))/2e-3).item())
print('autograd',[round(x,4) for x in g.tolist()]); print('finite  ',[round(x,4) for x in fd])
print('--- MSE')
def Lg(x): return ((m.get_outputs_with_adj(cam,exp_map_SO3xR3(x[None])[0])['rgb']-gt)**2).mean()
def camL(x):
    A=exp_map_SO3xR3(x[None]); c=copy.copy(cam)
    c.camera_to_worlds=torch.cat([torch.bmm(A[...,:3,:3],c2w[...,:3,:3]),c2w[...,:3,3:]+A[...,:3,3:]],-1)
    return ((m.get_outputs(c)['rgb']-gt)**2).mean()
for name,F in [('gauss',Lg),('camera',camL)]:
    x=torch.zeros(6,device=m.device,requires_grad=True); F(x).backward(); print(name,'autograd',[round(v*1e3,3) for v in x.grad.tolist()])
fd=[]
for i in range(6):
    e=torch.zeros(6,device=m.device); e[i]=5e-4
    with torch.no_grad(): fd.append(((Lg(e)-Lg(-e))/1e-3).item())
print('finite(gauss)',[round(v*1e3,3) for v in fd])
