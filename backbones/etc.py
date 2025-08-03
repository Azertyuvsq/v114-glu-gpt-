from etc import *

class Model(nn.Module):

	NAME:str
	
	@classmethod
	def load(cls, name):
		file = f'tmp/pt/{cls.NAME}_{name}.pt'
		print(f'[{VERT("LOADING")}] {file}')
		return torch.load(file, weights_only=False).to(device)

	def save(self, name, silent=False):
		file = f'tmp/pt/{self.NAME}_{name}.pt'
		torch.save(self, file)
		if not silent:
			print(f'[{VERT("SAVING")}] to {file}')

	def printparams(self):
		print(f'{self.NAME} : {netparameters(self):3_}')
		return self

	def dummy_forward(self):
		assert 0

	def freeze(self):
		for param in self.parameters(): param.requires_grad = False
		return self

class Print(nn.Module):
	def __init__(self, text):
		super().__init__()
		self.text = text
	def forward(self, x):
		print('Print', self.text, x.min().item(), x.max().item(), x.std().item())
		return x

####################################

class NormalLinear(nn.Linear):
	def __init__(self, in_features, out_features, div_std):
		super().__init__(in_features=in_features, out_features=out_features, bias=True)

		nn.init.normal_(self.weight, mean=0.0, std=(1.0 / div_std)**.5)
		nn.init.zeros_(self.bias)

class SimpleLinear(NormalLinear):
	def __init__(self, in_features, out_features, bias=True):
		super().__init__(in_features=in_features, out_features=out_features, div_std=1.0*in_features)

class KaimingLinear(nn.Linear):
	def __init__(self, in_features, out_features, bias=True, nonlinearity='relu'):
		super().__init__(in_features=in_features, out_features=out_features, bias=bias)

		nn.init.kaiming_normal_(self.weight, nonlinearity=nonlinearity)
		nn.init.zeros_(self.bias)

class Head(nn.Linear):
	def __init__(self, in_features, out_features, bias=True):
		super().__init__(in_features=in_features, out_features=out_features, bias=bias)

		nn.init.xavier_normal_(self.weight)
		nn.init.zeros_(self.bias)