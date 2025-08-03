from etc import *
from config import *

from backbones import *

from data.technical import *

class Policy(Model):

	def __init__(self):
		super().__init__()

	def dummy_forward(self):
		assert 0

	def lazyinint(self):
		self.dummy_forward()
		#	--- Initialise ---
		self.find_uninitialized_parameters()
		return self

	def printweights(self):
		for name, param in self.named_parameters():
			if param.requires_grad:
				print(f"{name}: {param.data.numel():3_}")

	def find_uninitialized_parameters(self):
		for name, param in self.named_parameters():
			if isinstance(param, UninitializedParameter):
				print(ROUGE(f"Uninitialized parameter: {name}"))
		for attr in dir(self):
			val = getattr(self, attr)
			if isinstance(val, types.ModuleType):
				print(ROUGE(f"Non-serializable module attribute: {attr}"))

	#	-----------------

	def all_weights(self):
		return cat([p.data.flatten() for p in self.parameters() if p.requires_grad], -1)

	def magnitude(self):
		for n,p in self.named_parameters():
			if isinstance(p.grad, type(None)) and p.requires_grad == True:
				print(n, 'has no grad')

		l = [
			oneflat(p.grad).abs().mean().item() for p in self.parameters() if p.requires_grad
		]

		return sum(l)/len(l)

	def weightmax(self):
		return max([
			oneflat(p.data).abs().max().item() for p in self.parameters() if p.requires_grad
		])

	def anynan(self):
		return torch.stack([
			torch.isnan(p).any() for p in self.parameters() if p.requires_grad
		]).any()

#############################################

class LHC_DataEmbending(nn.Module):
	def __init__(self, d):
		super().__init__()

		self.voc = nn.ModuleDict({
			**{
				m : nn.ModuleList([
					NormalLinear(1+2*(QUANTILES-1)+1, d, div_std=1.0)
					for _ in range(TECHNICAL.IN)
				])
				for m in ['o1m', 'o5m', 't1m']
			},
			**{
				'pnl' : NormalLinear((1+2*(QUANTILES-1)+1) * 2, d, div_std=1.0),
			}
		})

		self.pos = nn.ParameterDict({
			**{
				m : nn.Parameter(torch.randn(seq[m], d))
				for m in ['o1m', 'o5m', 't1m']
			},
			**{
				'pnl' : nn.Parameter(torch.randn(seq['pnl'], d))
			}
		})

	def forward(self, data:dict):

		#	data #[ B, S, F, 1+2*(Q-1)+1 ]

		#	--- Source Tokens ---

		tokens = cat([
			cat([
				cat([
					self.voc[m][i](data[m][:,:,i,:])*0.707 + 0.707*self.pos[m][None, :, :]
					for i in range(TECHNICAL.IN)
				], -2)	#[B,S*F,d]
				for m in ['o1m', 'o5m', 't1m']
			], -2),
			self.voc['pnl'](data['pnl'].flatten(-2,-1))*0.707 + 0.707*self.pos['pnl'][None, :, :],
		], -2)

		#	--- Masque ---

		_1   = lambda y,x: torch.ones (y,x, device=device).to(torch.bool)
		_0   = lambda y,x: torch.zeros(y,x, device=device).to(torch.bool)
		_tri = lambda t: torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))

		def choix_carré(x,y):
			if 'o' in y and 'o' in x:
				return _1(seq[y], seq[x])
			elif 'o' in y and 't' in x:
				return _0(seq[y], seq[x])
			elif 't' in y and 'o' in x:
				return _1(seq[y], seq[x])
			elif 't' in y and 't' in x:
				return _tri(Tclose)
			else:
				assert 0, (x,y)

		#	Mask sans pnl
		mask = cat([
			cat([
				choix_carré(x_m, y_m)
				for x_m in ['o1m','o5m','t1m']
					for x_i in range(TECHNICAL.IN)
			] + [
				_1(seq[y_m],Tclose) if 'o' in y_m else _tri(Tclose)
			], -1)
			for y_m in ['o1m','o5m','t1m']
				for y_i in range(TECHNICAL.IN)
		] + [
			cat([
				(_1(Tclose,seq[x_m]) if 'o' in x_m else _tri(Tclose))
				for x_m in ['o1m','o5m','t1m']
					for x_i in range(TECHNICAL.IN)
			] + [
				_tri(Tclose)
			], -1)
		], -2)

		#	--- Zones logiques ---
		zones = [
			seq['o1m'] * TECHNICAL.IN,
			seq['o5m'] * TECHNICAL.IN,
			seq['t1m'] * TECHNICAL.IN,
			seq['pnl'] * 1,
		]

		return tokens, mask, zones