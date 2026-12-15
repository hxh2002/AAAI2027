import hashlib

import numpy as np
from cdgauge_v5.core import Field,jacobian,euler_map,rk4_map,rk4_jacobian,strict_bound

def f(): return Field(np.zeros(2),np.array([[0.,.2],[-.3,0.]]),np.zeros(1),np.zeros((1,1)),np.ones((1,2,1)),'standard',1,1,1)
def test_jacobian_autodiff():
 import torch
 x=np.array([.3,-.8,.4]); field=f(); t=torch.tensor(x,dtype=torch.float64,requires_grad=True)
 def fun(q):
  th,ph=q[:2],q[2:]; return torch.cat([(torch.tensor(field.K)*torch.sin(th[None,:]-th[:,None])).sum(1)+(torch.tensor(field.K_drive[0])*torch.sin(ph[None,:]-th[:,None])).sum(1),torch.zeros(1,dtype=q.dtype)])
 np.testing.assert_allclose(jacobian(field,x),torch.autograd.functional.jacobian(fun,t).numpy(),rtol=1e-12,atol=1e-12)
def test_rk4_chain_and_bounds():
 field=f(); z=np.array([.2,-.3,.5]); h=.01
 eps=1e-6; numeric=np.column_stack([(rk4_map(field,z+np.eye(3)[i]*eps,h)-rk4_map(field,z-np.eye(3)[i]*eps,h))/(2*eps) for i in range(3)])
 np.testing.assert_allclose(rk4_jacobian(field,z,h),numeric,rtol=1e-6,atol=1e-7)
 bounds=strict_bound(field)
 assert bounds['full']['M_upper']>0
 assert bounds['full']['row_max_exact'] != bounds['main']['row_max_exact']
 assert all('/' in x for x in bounds['full']['row_sum_exact'])

def test_bound_all_classes_and_drive_cross_term():
 field=Field(np.zeros(1),np.zeros((1,1)),np.zeros(1),np.zeros((1,1)),np.array([[[0.2]], [[0.7]]]),'standard',1,1,1)
 b=strict_bound(field)
 assert b['per_class']['0']['full']['M_upper'] < b['per_class']['1']['full']['M_upper']
 assert b['full']['worst_class_id'] == 1
 assert b['factor']['M_upper'] == 0.0
 assert b['per_class']['1']['main']['M_upper'] > 0
 assert b['main_internal']['M_upper'] == 0.0
 assert b['per_class']['1']['full']['M_square_ge_row_col_product']
 assert b['per_class']['1']['full']['strict_margin_exact'] is not None

def test_factor_certificate_and_scan_tracks():
 from cdgauge_v5.certify import factor_certificate
 from cdgauge_v5.runner import scan
 field=f(); phi=np.array([.2]); cert=factor_certificate(field,phi,.1)
 assert cert['status']=='certified' and cert['sign']==1
 states={c:np.zeros((2,field.d)) for c in range(field.classes)}
 schemes=[{'id':'euler_3','solver':'euler','num_steps':3,'total_time':0.3,'h':0.1},
          {'id':'rk4_3','solver':'rk4','num_steps':3,'total_time':0.3,'h':0.1}]
 rows,negatives=scan(field,states,[0],schemes,['A_fixed_state','B_reintegrated_trajectory'],1,[0])
 assert negatives==[]
 assert sum(r['track']=='A_fixed_state' for r in rows)==4
 assert sum(r['track']=='B_reintegrated_trajectory' for r in rows)==12
 assert all('zero' in r and 'nonfinite' in r and 'state_sha256' in r for r in rows)
 for scheme in schemes:
  assert abs(scheme['h']*scheme['num_steps']-scheme['total_time'])<1e-12
 a=[r for r in rows if r['track']=='A_fixed_state']
 assert {r['state_sha256'] for r in a}=={hashlib.sha256(np.zeros(field.d).tobytes()).hexdigest()}
 assert {r['scheme_id'] for r in a}=={'euler_3','rk4_3'}

def test_scan_reports_negative_state_and_track_metadata():
 from cdgauge_v5.runner import scan
 field=Field(np.zeros(1),np.zeros((1,1)),np.zeros(2),np.array([[0.,10.],[10.,0.]]),
             np.zeros((1,1,2)),'standard',1,1,1)
 states={0:np.zeros((1,3))}
 schemes=[{'id':'euler_1','solver':'euler','num_steps':1,'total_time':0.1,'h':0.1}]
 rows,negatives=scan(field,states,[0],schemes,['A_fixed_state'],0,[])
 assert len(negatives)==1
 row=rows[negatives[0]['record_index']]
 assert row['sign']==-1 and row['track']=='A_fixed_state' and row['total_time']==0.1


def test_bound_dominates_sampled_spectral_norm():
 from cdgauge_v5.core import jacobian
 field=Field(np.zeros(1),np.zeros((1,1)),np.zeros(1),np.zeros((1,1)),np.array([[[2.]]]),'standard',1,1,1)
 b=strict_bound(field)
 J=np.array([[-2.,2.],[0.,0.]])
 assert b['per_class']['0']['full']['M_upper']>=np.linalg.norm(J,2)
 rng=np.random.default_rng(7); n,m=3,2
 K=rng.normal(size=(n,n)); np.fill_diagonal(K,0)
 C=rng.normal(size=(m,m)); np.fill_diagonal(C,0)
 G=rng.normal(size=(2,n,m))
 field=Field(rng.normal(size=n),K,rng.normal(size=m),C,G,'standard',1,1,1)
 b=strict_bound(field)
 for c in range(2):
  M=b['per_class'][str(c)]['full']['M_upper']
  for _ in range(100):
   z=rng.uniform(-np.pi,np.pi,n+m)
   assert np.linalg.norm(jacobian(field,z,c),2)<=M


def test_generated_states_are_explicit():
 from cdgauge_v5.runner import load_states
 cfg={'initial_state':'generated','allow_synthetic_initial_state':False,'seed':1,'samples':1}
 import pytest
 with pytest.raises(ValueError,match='allow_synthetic_initial_state'):
  load_states(cfg,3,[0])
 cfg['allow_synthetic_initial_state']=True
 bank,kind=load_states(cfg,3,[0,1])
 assert kind=='synthetic_generated_not_historical' and set(bank)=={0,1}


def test_scheme_schema_is_strict():
 from cdgauge_v5.runner import validate_schemes
 import pytest
 good=[{'id':'e','solver':'euler','num_steps':10,'total_time':1.0}]
 parsed=validate_schemes(good)
 assert parsed[0]['h']==0.1
 with pytest.raises(ValueError,match='exactly'):
  validate_schemes([{'id':'e','solver':'euler','num_steps':10}])
 with pytest.raises(ValueError,match='unsupported solver'):
  validate_schemes([{'id':'e','solver':'midpoint','num_steps':10,'total_time':1.0}])
 with pytest.raises(ValueError,match='positive integer'):
  validate_schemes([{'id':'e','solver':'euler','num_steps':0,'total_time':1.0}])
 with pytest.raises(ValueError,match='unique'):
  validate_schemes(good+good)


def test_archived_trajectory_time_index_is_explicit(tmp_path):
 import numpy as np
 from cdgauge_v5.runner import load_states
 states=np.zeros((2,4,3)); states[:,0,:]=0.5
 np.save(tmp_path/'states_class00.npy',states)
 cfg={'initial_state':str(tmp_path),'allow_synthetic_initial_state':False,'samples':2}
 bank,kind=load_states(cfg,3,[0])
 assert kind=='historical_class_stratified_bank+first_time_index_zero'
 assert np.allclose(bank[0],0.5)

