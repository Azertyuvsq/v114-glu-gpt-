from etc import *
from config import *

from data.technical import TECHNICAL
from data.pnl import PNL
from data.z import Z

from env.mdp import *

from policy.base import *

from backbones import *

class LHC(Policy):
	
	NAME = "LHC"

	def __init__(self):
		super().__init__()

		self.embending = LHC_DataEmbending(128)

		self.gpt = GPT(
			Le=10, Ld=4,
			d=128,
			h=16, katt=2,
			kff=4,
		)

		'''self.gpt = UNIQUE(
			Le=10, Ld=5,
			d=128,
			h=6, ka=2,
			kf=4,
		)'''

		self.head = Head(128, 2*2)

		self.to(device)

	def forward(self, data:dict):

		img,mask,_ = self.embending(data)

		#	--- Src & Tgt ---
		src, tgt = img[:, :-Tclose, :], img[:, -Tclose:, :]
		enc_mask        = mask[:-Tclose, :-Tclose]
		dec_causal_mask = mask[-Tclose:, -Tclose:]
		dec_cross_mask  = mask[-Tclose:, :-Tclose]
		
		#	--- GPT ---
		logits = self.gpt(
			src=src, tgt=tgt,
			enc_mask=enc_mask, dec_causal_mask=dec_causal_mask, dec_cross_mask=dec_cross_mask
		)
		
		return self.head(logits).reshape(logits.size(0), Tclose, 2, 2)

	def dummy_forward(self, bsize=17):
		smart = Z(split='test')
		seeds = smart.get_seeds(bsize)
		uselhc = UseLHC(self, smart=smart, seeds=seeds)
		with torch_train(self):
			uselhc.forward_Tclose().sum().backward()

class UseLHC:
	def __init__(self, Lhc, smart, seeds, to_Tclose=Tclose):
		self.policy = Lhc
		self.bsize  = seeds.size(0)
		self.zdata  = smart.get_zscored(seeds, to_Tclose=to_Tclose)
	
	def forward_Tclose(self):
		l = self.policy(self.zdata)
		return l.reshape(self.bsize, Tclose, 2, 2)

class Test_LHC:

	def __init__(self, Lhc:LHC, bsize):
		self.Lhc = Lhc
		#
		self.z_test = Z(split='test')
		#
		self.bsize = bsize

	best = 0.0 

	def step(self):

		seeds = self.z_test.get_seeds(self.bsize)
		uselhc = UseLHC(self.Lhc, self.z_test, seeds=seeds)

		with torch_eval(self.Lhc):
			#
			pnl = self.z_test.pnl.get_pnl_mdp(seeds)
			#
			l = uselhc.forward_Tclose()
			#
			hard_π = MDP_LHC.hard(l)
			#
			hard_PO_Lhc = MDP_LHC.get_positive(pnl, hard_π)
				
			#	===================================

			self.hard_LHC_positif += [hard_PO_Lhc.item()]

		torch.cuda.empty_cache()
		torch.cuda.reset_peak_memory_stats()
		torch.cuda.reset_accumulated_memory_stats()
		gc.collect()

		last = self.hard_LHC_positif[-1]
		if last > self.best:
			self.Lhc.save('BEST')
			self.best = last

	hard_LHC_positif, soft_LHC_positif = [0], [0]

	def __str__(self):
		return f':+:{VERT(pourcent(self.hard_LHC_positif[-1]))}%'

	def plot(self):
		fig, ax = plt.subplots(1)

		ax.set_title('Positif')
		ax.plot(self.hard_LHC_positif[1:], '-', label='hard')

if __name__ == "__main__":
	if argv[1] == "build":
		lhc = LHC()
		lhc.lazyinint()
		lhc.printparams()
		lhc.save('0')

		print(summary(lhc, verbose=0))

		test_lhc = Test_LHC(lhc, bsize=72)
		for _ in range(2):
			test_lhc.step()
			print(test_lhc)
		test_lhc.plot()