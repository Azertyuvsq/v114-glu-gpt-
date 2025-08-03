from etc import *
from config import *

from data.ohlcv import OHLCV
from data.technical import TECHNICAL
from data.pnl import PNL

class Data:
	def __init__(self, split):
		self.te  = TECHNICAL()
		self.pnl = PNL()

		__some = self.te.seeds[:-Tclose-1]

		self.len_somme = len(__some) 

		self.valid_seeds = __some[-TEST:] if split == 'test' else __some[:-TEST]
		self.split = split

	def _get_seeds(self, N, to_Tclose=Tclose):
		return self.valid_seeds[torch.randint(0, self.valid_seeds.size(0), [N], device=device)]

	def _get_data(self, seeds, to_Tclose=Tclose):
		return {
			'o1m'  : self.te.get_tokens  (seeds=seeds                          , m='1m' , N=-ms['1m' ]),
			'o5m'  : self.te.get_tokens  (seeds=seeds - ms['1m']*1             , m='5m' , N=-ms['5m' ]),
			'o15m' : self.te.get_tokens  (seeds=seeds - ms['1m']*1 - ms['5m']*5, m='15m', N=-ms['15m']),
			#
			't1m' : self.te.get_tokens   (seeds=seeds+1, m='1m', N=to_Tclose) if to_Tclose else None,
			'pnl' : self.pnl.get_pnl_data(seeds=seeds  , to_Tclose=to_Tclose) if to_Tclose else None,
		}

class Parse:
	@staticmethod
	def filename(name):
		return f'tmp/z/{name}_quantiles.pt'

	def __init__(self, name):
		self.quantiles = torch.load( self.filename(name) ).to(device) #[F,Q]

	def __call__(self, x):
		_,Q_1 = self.quantiles.shape
		
		a, b = self.quantiles[None,None, :, :-1], self.quantiles[None, None, :, +1:]

		avant = torch.where(x[:,:,:] <= a[:,:,:,+0], 1.0, 0.0)[:,:,:,None]
		wh = torch.where((a < x[:,:,:,None]) & (x[:,:,:,None] < b), 1.0, 0.0)
		apres = torch.where(x[:,:,:] >= b[:,:,:,-1], 1.0, 0.0)[:,:,:, None]
		ab = (x[:,:,:,None] - a) / (b - a)

		gd = stack([wh*(1-ab), wh*(ab)], -1) #[B,S,F,Q,2]
		gd = gd.flatten(-2, -1) #[B,S,F,2,Q]

		out = cat([avant, gd, apres], -1) #[B, S, F, 1+2*(Q-1)+1]

		assert not torch.isnan(out).any() and torch.isfinite(out).all()

		return out

class Z(Data):
	def __init__(self, split):
		super().__init__(split)

		self.parse = {
			m : Parse(m) for m in seq
		}

	#	===============================

	def get_seeds(self, N):
		return self._get_seeds(N)

	def get_zscored(self, seeds, to_Tclose=Tclose):
		data = self._get_data(seeds=seeds, to_Tclose=to_Tclose)
		return {
			k : (self.parse[k](data[k]) if not isinstance(data[k], type(None)) else None)
			for k in seq
		}

	#	=========================

	@staticmethod
	def command_make_quantiles():
		print(JAUNE("[...] Bulding technical quantiles"))

		#	--- Sample ---
		data = Data('train')
		seeds = data._get_seeds(100_000)
		data = data._get_data(seeds=seeds)

		for k,x in data.items():
			print(TITRE(k))

			#	--- Flat data [_,F]
			x = x.reshape(x.size(0)*x.size(1), x.size(2))

			#	--- Quantiles
			_Q = QUANTILES
			q = (torch.arange(1, _Q + 1, device=device) - 0.5) / _Q
			quantiles = torch.quantile(x, q, dim=0).transpose(-1,-2) #[F,Q]
			
			#	--- print
			print(quantiles.shape, "min/max :", quantiles.min().item(), quantiles.max().item())
			
			#	--- save [F,Q]
			torch.save(quantiles, Parse.filename(k))

	@staticmethod
	def command_plot():
		z = Z('train')

		seeds = z.get_seeds(1)
		zdata = z.get_zscored(seeds)

		for m,x in zdata.items():

			A = int(zdata[m].size(-2)**.5)+1
			#
			fig, ax = plt.subplots(A,A)
			fig.suptitle(m)
			#
			for a in range(A):
				for b in range(A):
					f = a*A+b
					if f < zdata[m].size(-2):
						ax[a][b].imshow(x[0, :, f, :].detach().cpu().numpy())
		
		plt.show()

if __name__ == "__main__":
	Z.command_make_quantiles()
	Z.command_plot()