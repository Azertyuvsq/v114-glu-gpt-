from etc import *
from config import *

from data.technical import TECHNICAL
from data.pnl import PNL
from data.z import Z

from env.mdp import *

from policy.base import *

from backbones import *

class WOL(Policy):
	
	NAME = "WOL"

	def __init__(self):
		super().__init__()

		d = 128
		h = 8
		L = 7

		assert (2*d) % h == 0

		self.voc_o1m = NormalLinear(QUANTILES['o1m'] * (TECHNICAL.IN), d, div_std=TECHNICAL.IN)
		self.voc_o5m = NormalLinear(QUANTILES['o5m'] * (TECHNICAL.IN), d, div_std=TECHNICAL.IN)
		
		self.pos_o1m = nn.Parameter(torch.randn(ms['1m'], d))
		self.pos_o5m = nn.Parameter(torch.randn(ms['5m'], d))
		self.pos_ooo = nn.Parameter(torch.randn(1, d))

		_ones   = lambda y,x: torch.ones (y,x).to(torch.bool)
		_zeros  = lambda y,x: torch.zeros(y,x).to(torch.bool)
		_causal = lambda t: torch.tril(torch.ones((t, t), dtype=torch.bool))

		mask = cat([
			cat([_ones(ms['1m'],ms['1m']), _ones(ms['1m'],ms['5m']), _ones(ms['1m'],1)], -1),
			cat([_ones(ms['5m'],ms['1m']), _ones(ms['5m'],ms['5m']), _ones(ms['5m'],1)], -1),
			cat([_ones(    1   ,ms['1m']), _ones(    1   ,ms['5m']), _ones(   1    ,1)], -1),
		], -2)

		self.bert = Bert(L=L, d=d, h=h, mask=mask)

		self.head = Head(d, 2*2)

		self.to(device)

	def forward(self, data:dict):
		o1m = self.voc_o1m(data['o1m'].flatten(-2, -1))*0.707 + 0.707*self.pos_o1m[None, :, :]
		o5m = self.voc_o5m(data['o5m'].flatten(-2, -1))*0.707 + 0.707*self.pos_o5m[None, :, :]
		ooo = self.pos_ooo[None, :, :].repeat(o1m.size(0), 1, 1)
		#
		src = cat([
			o1m,
			o5m,
			ooo,
		], -2)
		#
		out = self.bert(src)[:, o1m.size(1)+o5m.size(1):, :]
		#
		return self.head(out).reshape(out.size(0), 2, 2)

	def dummy_forward(self, bsize=53):
		z = Z(split='test')
		seeds = z.get_seeds(bsize)
		usewoL = UseWOL(self, z=z, seeds=seeds)
		with torch_train(self):
			usewoL.forward_Tclose().sum().backward()

class UseWOL:
	def __init__(self, woL, z, seeds):
		self.policy = woL
		self.bsize  = seeds.size(0)
		self.zdata  = z.get_zscored(seeds, to_Tclose=0)
	
	def forward_Tclose(self):
		l = self.policy(self.zdata)
		return l.reshape(self.bsize, 2, 2)

class Test_WOL:

	def __init__(self, woL:WOL, bsize):
		self.woL = woL
		self.z_test = Z(split='test')
		self.cached_vs0 = Cached_Vs0('test')
		self.bsize = bsize

	best = 0.0

	def step(self):

		seeds = self.z_test.get_seeds(self.bsize)
		usewoL = UseWOL(self.woL, self.z_test, seeds=seeds)

		with torch_eval(self.woL):
			#
			#pnl = self.z_test.pnl.get_pnl_mdp(seeds)
			Vs0 = self.cached_vs0.get(seeds)
			#
			l = usewoL.forward_Tclose()
			#
			hard_π = MDP_WOL.hard(l)
			#
			hard_PO_woL = MDP_WOL.get_positive(Vs0, hard_π)
				
			#	===================================

			self.hard_WOL_positif += [hard_PO_woL.item()]

		torch.cuda.empty_cache()
		torch.cuda.reset_peak_memory_stats()
		torch.cuda.reset_accumulated_memory_stats()
		gc.collect()

		last = self.hard_WOL_positif[-1]
		if last > self.best:
			self.woL.save('BEST')
			self.best = last

	hard_WOL_positif = [0]

	def __str__(self):
		return f':+:{VERT(pourcent(self.hard_WOL_positif[-1]))}%'

	def plot(self):
		fig, ax = plt.subplots(1)

		ax.set_title('Positif')
		ax.plot(self.hard_WOL_positif, '-', label='hard')

if __name__ == "__main__":
	if argv[1] == "build":
		wol = WOL()
		wol.lazyinint()
		wol.printparams()
		wol.save('0')

		print(summary(wol, verbose=0))

		test_wol = Test_WOL(wol, bsize=72)
		for _ in range(2):
			test_wol.step()
			print(test_wol)
		test_wol.plot()