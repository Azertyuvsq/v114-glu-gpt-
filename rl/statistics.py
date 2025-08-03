from _all import *

class OldStatistics:
	def __init__(self, model):
		self.model = model

		self.stats = {
			'l_norm':[],
			'l_max' :[],
			'l_min' :[],
			#
			'σ' : [],
		}

	def __str__(self):
		return f'σ={format_float(self.stats['σ'][-1])} μ={format_float(self.stats['l_norm'][-1])}'

	def add(self, dict):
		l, π = dict['l'], dict['π']
		#
		self.stats['l_norm'].append(l.abs().mean().item())
		self.stats['l_max' ].append(l.max().item())
		self.stats['l_min' ].append(l.min().item())
		#
		self.stats['σ'].append(π.var(dim=[0]).mean().item())

	def plot(self):
		fig, ax = plt.subplots(2,3)
		fig.suptitle(f'Statistics of {self.model.NAME}')
		#
		ax[0][0].set_title('Running norm')
		ax[0][1].set_title('Running max')
		ax[0][2].set_title('Running min')
		#
		ax[0][0].plot(self.stats['l_norm'])
		ax[0][1].plot(self.stats['l_max'])
		ax[0][2].plot(self.stats['l_min'])
		#
		ax[1][2].set_title('Running σ')
		ax[1][2].plot(self.stats['σ'])

class NewStatistics:
	def __init__(self, what:list[str]):
		self.what = what
		self.N = len(what)
		self.stats = {
			w:[] for w in what
		}
		self.its = 0

	def new(self):
		self.its += 1
		for w in self.stats.keys():
			self.stats[w].append([])

	def add(self, what):
		for w, value in what.items():
			self.stats[w][-1].append(value)

	def plot(self):
		A = int(self.N**.5)+1
		#
		K = len(self.stats[self.what[0]][0])
		#
		if K > 1:
			fig, ax = plt.subplots(A,A)
			for ai in range(A):
				for aj in range(A):
					if ai*A+aj < self.N:
						for k in range(self.its-1):
							ax[ai][aj].plot(lrange(k*K, k*K+K), self.stats[self.what[ai*A+aj]][k])
						ax[ai][aj].set_title(self.what[ai*A+aj])

		elif K == 1:
			fig, ax = plt.subplots(A,A)
			for ai in range(A):
				for aj in range(A):
					if ai*A+aj < self.N:
						ax[ai][aj].plot([ i for ks in self.stats[self.what[ai*A+aj]] for i in ks ])
						ax[ai][aj].set_title(self.what[ai*A+aj])