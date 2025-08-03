from etc import *
from config import *

from data.ohlcv import OHLCV

class PRIXS:
	def __init__(self):
		dfs = OHLCV().load()

		self.prixs = cutensor(dfs[MRK]['Close'])

	def get_p0(self, seeds):
		p0 = self.prixs[seeds]
		return p0

	def get_p1(self, seeds):
		p1 = stack([
			self.prixs[seeds+t1]
			for t1 in range(1,Tclose+1+1)
		], -1) #[B,T+1]
		return p1

	def get_p0p1(self, seeds):
		p0 = self.get_p0(seeds)
		p1 = self.get_p1(seeds)
		return p0, p1

class PNL(PRIXS):

	def get_t1_and_seeds_indices(self, seeds, to_Tclose=Tclose):
		assert to_Tclose <= Tclose

		t1 = torch.arange(1, to_Tclose+1, device=device)[None, :].repeat(seeds.size(0),1)
		open_seeds = seeds[:,None].repeat(1, to_Tclose)

		t1         = t1        .reshape(seeds.size(0)*to_Tclose)
		open_seeds = open_seeds.reshape(seeds.size(0)*to_Tclose)

		return open_seeds, t1

	###############################
	
	def _get_pnl_t1(self, open_seeds, t1):
		
		assert torch.all(t1 > 0) and torch.all(t1 <= Tclose+1)

		p0 = self.prixs[open_seeds   ]
		p1 = self.prixs[open_seeds+t1]

		btcs = (Uini/p0)

		delta = btcs*(p1-p0)
		fees  = btcs*(p1+p0)*FEE

		#	Leviers
		achat = +delta - fees
		vente = -delta - fees

		#
		return stack([achat, vente], -1) #[B,L]

	def get_pnl_mdp(self, seeds):
		return stack([
			self._get_pnl_t1(seeds, seeds*0+1+t)
			for t in range(Tclose+1)
		], -2)

	###############################

	def get_pnl_data(self, seeds, to_Tclose=Tclose):
		assert to_Tclose <= Tclose
		return stack([
			self._get_pnl_t1(seeds, seeds*0+1+t)
			for t in range(to_Tclose)
		], -2)