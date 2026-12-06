import copy,importlib.util
from pathlib import Path
import pytest,torch
p=Path(__file__).with_name('ppo_core_candidate.py');spec=importlib.util.spec_from_file_location('candidate',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture():
 torch.set_num_threads(2);torch.manual_seed(901)
 actor=torch.nn.Sequential(torch.nn.Linear(197,32),torch.nn.Tanh(),torch.nn.Linear(32,29));critic=m.Critic();features=torch.randn(11,197)
 with torch.no_grad():mean=actor(features);sample=mean+.1*torch.randn_like(mean);lp=m.log_prob(mean,sample)
 episode=dict(complete=True,features=features,sample=sample,log_prob=lp,reward=torch.arange(11,dtype=torch.float32),gate=torch.tensor([0.,0.,1.,1.,1.,0.,1.,1.,1.,1.,1.]))
 return actor,critic,episode

def test_finite_episode_returns_and_termination():
 advantage,returns=m.episodic_gae(torch.tensor([1.,2.,3.]),torch.tensor([.5,1.,2.]),1.,1.)
 assert torch.equal(returns,torch.tensor([6.,5.,3.])) and torch.equal(advantage,torch.tensor([5.5,4.,1.]))
 _,one=m.episodic_gae(torch.tensor([7.]),torch.tensor([9.]),.99,.95);assert one.item()==7.
 with pytest.raises(ValueError):m.episodic_gae(torch.tensor([]),torch.tensor([]))

def test_gaussian_raw_likelihood_and_tamper_rejection():
 actor,critic,episode=fixture();mean=actor(episode['features'])
 expected=torch.distributions.Normal(mean,.1).log_prob(episode['sample']).sum(-1)
 assert torch.allclose(m.log_prob(mean,episode['sample']),expected,atol=1e-5)
 bad=dict(episode,log_prob=episode['log_prob']+1.)
 with pytest.raises(ValueError):m.assemble([bad],actor,critic,'cpu')
 with pytest.raises(ValueError):m.assemble([dict(episode,complete=False)],actor,critic,'cpu')
 with pytest.raises(ValueError):m.assemble([dict(episode,gate=torch.zeros(11))],actor,critic,'cpu')

def test_episode_returns_do_not_bootstrap_across_reset():
 actor,critic,episode=fixture();other=dict(episode,reward=episode['reward']+100.)
 together=m.assemble([episode,other],actor,critic,'cpu');alone=m.assemble([episode],actor,critic,'cpu')
 assert torch.equal(together['returns'][:11],alone['returns'])
 assert not torch.equal(together['returns'][11:],alone['returns'])

def test_only_positive_gate_actor_samples_update_and_anchor_stays_frozen():
 actor,critic,episode=fixture();anchor=copy.deepcopy(actor).requires_grad_(False);old=copy.deepcopy(actor.state_dict());frozen=copy.deepcopy(anchor.state_dict())
 batch=m.assemble([episode],actor,critic,'cpu');ao=torch.optim.Adam(actor.parameters(),lr=1e-5);co=torch.optim.Adam(critic.parameters(),lr=3e-4)
 result=m.optimize(actor,critic,anchor,ao,co,batch,torch.Generator().manual_seed(44))
 assert result['actor_updates']>0 and result['critic_updates']>0
 assert all(r['actor_samples']==8 for r in result['steps'])
 assert any(not torch.equal(v,actor.state_dict()[k]) for k,v in old.items())
 assert all(torch.equal(v,anchor.state_dict()[k]) for k,v in frozen.items())
 assert all(torch.isfinite(p).all() for p in actor.parameters())
