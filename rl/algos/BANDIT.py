from rl.statistics import *

from rl.learn import Learn

class BANDIT(Learn):

	@staticmethod
	def get_old(use, Z, cached, seeds):

		with torch_eval(use.policy):
			l = use.forward_Tclose()
			π = MDP.soft(l)
			
			Vs0 = cached.get(seeds)

			A = MDP_WOL.get_Asa(Vs0, π)

			Ã = A / A.pow(2).mean().sqrt()

		return {
			'l':l,
			'π':π,
			'Ã':Ã,
		}

	#	==========================================

	@staticmethod
	def get_new(use, Z):

		with torch_train(use.policy):
			l = use.forward_Tclose()
			π = MDP.soft(l)
			
		return {
			'l':l,
			'π':π
		}

	def __init__(self, command, parameters):

		assert command in ['start', 'continue']

		self.z_train = Z('train')
		self.z_test  = Z('test' )

		self.cached_test  = Cached_Vs0('test')
		self.cached_train = Cached_Vs0('train')

		p = {
			**{
				'C'  : '512',
				'lr' : '1e-4',
				'ß'  : '0.0',
			},
			**parameters,
		}

		print(p)

		#	======= Train =======
		self.C = int(p['C'])
		self.ß = float(p['ß'])

		#	=======  Net  =======
		self.policy = WOL.load('0' if command=='start' else 'A')
		self.adam = AdamW(
			filter(lambda p: p.requires_grad, self.policy.parameters()), 
			lr=float(p['lr'])
		)

		#	=====================
		
		self.test_perf = Test_WOL(self.policy, bsize=512)
		self.old_stats = OldStatistics(self.policy)
		self.new_stats = NewStatistics(['ppo', 'H', 'magnitude', 'weightmax', 'step Max'])
		self.total_majs = 0

		print(VERT('[OK] Build PPO'))

	#	=============================================

	def 𝓛PPO(πnew, πold, Ã):
		return -(πold*πnew.log()*Ã).sum(-1).mean()

	def 𝓛H(πold, πnew, ß):
		
		𝓛H = -(πold*πnew*πnew.log()).sum(-1)

		#πold*entropy(πnew)

		return -ß*𝓛H.mean()

	#	=============================================

	def train(self):
		seeds = self.z_train.get_seeds(self.C)
		use = UseWOL(self.policy, self.z_train, seeds)
		old = BANDIT.get_old(use, self.z_train, self.cached_train, seeds)

		self.old_stats.add(old)
		self.new_stats.new()

		new = BANDIT.get_new(use, self.z_train)

		𝓛PPO = BANDIT.𝓛PPO(πnew=new['π'], πold=old['π'], Ã=old['Ã'])
		𝓛H   = BANDIT.𝓛H  (πnew=new['π'], πold=old['π'], ß=self.ß)
		𝓛    = 𝓛PPO + 𝓛H

		befor_weights = self.policy.all_weights()
		self.adam.zero_grad()
		𝓛.backward()
		torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
		self.adam.step()
		after_weights = self.policy.all_weights()

		self.new_stats.add({
			'ppo' : 𝓛PPO.item(),
			'H'   : 𝓛H  .item(),
			'magnitude' : self.policy.magnitude(),
			'weightmax' : self.policy.weightmax(),
			'step Max'  : (after_weights-befor_weights).abs().max().item(),
		})

		self.total_majs += 1

	def test(self):
		self.test_perf.step()

	def __str__(self):
		return f'{self.policy.NAME} its={self.total_majs:3_} {self.old_stats} {self.test_perf}'

	def end(self):
		self.old_stats.plot()
		self.new_stats.plot()
		self.test_perf.plot()
		plt.show()