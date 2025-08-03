from etc import *
from config import *

from data.z import *

class MDP:
	def soft(l): return F.softmax(l, -1)
	def hard(l): return one_hot_argmax(l, -1)




class MDP_LHC(MDP):

	def get_R(pnl, πLhc):
		_R = torch.zeros([pnl.size(0), 2], device=device, dtype=float32, requires_grad=True)
		_P = torch.ones ([pnl.size(0), 2], device=device, dtype=float32, requires_grad=True)

		for t_c in range(T):
			_R = _R + πLhc[:, t_c, :, 1] * pnl[:, t_c, :] * _P
			_P = _P * πLhc[:, t_c, :, 0]
		_R = _R + pnl[:, (T+1)-1, :] * _P

		return _R

	def get_Qsa(pnl, πLhc):

		pnl = pnl[:,:,:] #[b,T+1,L]

		πh = πLhc[:, :, :, 0] #[B,T,L]
		πc = πLhc[:, :, :, 1] #[B,T,L]

		#	=== Value s ===
		_Vhc = torch.zeros([pnl.size(0), T, 2], device=device, dtype=float32)
		for t_c in list(range(T))[::-1]:
			#
			_Q_h = _Vhc[:, t_c+1, :] if t_c!=T-1 else pnl[:, -1, :]
			_Q_c = pnl[:, t_c, :]
			#
			_Vhc[:, t_c, :] = _Vhc[:, t_c, :] + (_Q_h*πh[:, t_c, :] + _Q_c*πc[:, t_c, :])

		#	=== Q values ===
		Qh = cat([_Vhc[:, 1:, :], pnl[:, -1:, :] ], 1)
		Qc = pnl[:, :-1, :]
		
		#	Binary Q value
		return stack([Qh, Qc], -1) #[B,T,L,2]

	def get_Vsa(pnl, πLhc):
		Q = MDP_LHC.get_Qsa(pnl, πLhc)
		return (Q*πLhc).sum(-1, keepdim=True) #[B,T,L,1]

	def get_Asa(pnl, πLhc):
		Q = MDP_LHC.get_Qsa(pnl, πLhc)
		V = MDP_LHC.get_Vsa(pnl, πLhc)
		return (Q-V)[:,:,:,:]

	def get_Es0(pnl, πLhc):
		return MDP_LHC.get_Vsa(pnl, πLhc).squeeze(-1)[:, 0, :]	#[B,L]

	def get_positive(pnl, πLhc):
		E = MDP_LHC.get_Es0(pnl, πLhc)
		return F.relu(E).sum() / E.abs().sum() 

	@staticmethod
	def get_Ps(πLhc):

		Ps = torch.zeros([πLhc.size(0), Tclose, 2], device=device, dtype=float32)
		Ps[:, 0, :] = 1.0
		for t_c in range(1, Tclose):
			Ps[:, t_c, :] = Ps[:, t_c-1, :] * πLhc[:, t_c-1, :, 0]

		return Ps # ~ PLhc

	@staticmethod
	def get_Psτ(πLhc):

		Ps = MDP_LHC.get_Ps(πLhc)

		Psτ = Ps / Ps.sum()

		return Psτ

	@staticmethod
	def get_Usτ(πLhc):

		Ps = MDP_LHC.get_Ps(πLhc)

		Psτ = Ps / Ps.sum()
		Usτ = torch.ones_like(Psτ)/Psτ.numel()

		return Usτ




class Cached_Vs0:
	def __init__(self, split):
		self.z = Z(split)
		self.Vs0 = torch.load(f'tmp/{split}_Vs0.pt').to(device)
		self.split = split

	def get(self, seeds):
		return self.Vs0[ seeds-self.z.valid_seeds[0] ]






class MDP_WOL(MDP):

	def get_Qsa(Vs0, πwoL):
		q = Vs0.unsqueeze(-1)
		return cat([q, torch.zeros_like(q)], -1) #[B,L,2]

	def get_Vsa(Vs0, πwoL):
		Q = MDP_WOL.get_Qsa(Vs0, πwoL)
		return (Q*πwoL).sum(-1, keepdim=True) #[B,L,1]

	def get_Asa(Vs0, πwoL):
		Q = MDP_WOL.get_Qsa(Vs0, πwoL)
		V = MDP_WOL.get_Vsa(Vs0, πwoL)
		return (Q-V)[:,:,:]

	def get_Es0(Vs0, πwoL):
		return MDP_WOL.get_Vsa(Vs0, πwoL).squeeze(-1)	#[B,L]

	def get_positive(Vs0, πwoL):
		E = MDP_WOL.get_Es0(Vs0, πwoL)
		return F.relu(E).sum() / E.abs().sum()

	@staticmethod
	def get_Ps(πwoL):
		return torch.ones(πwoL)[:,:,0] #[B,S]

	@staticmethod
	def get_Psτ(πwoL, ε=0.0):

		greedy_fLhc = πLhc*(1-ε) + (torch.ones_like(πLhc)*0.5)*(ε-0)

		Ps = MDP_LHC.get_Ps(greedy_fLhc)

		Psτ = Ps / Ps.sum()
		Usτ = torch.ones_like(Psτ)/Psτ.numel()

		e = 0.7
		return Psτ*(1-e) + Usτ*(e-0)