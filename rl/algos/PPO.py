from rl.statistics import *

from rl.learn import Learn

class PPO(Learn):

	@staticmethod
	def get_old(use, Z, seeds):

		with torch_eval(use.policy):
			l = use.forward_Tclose()
			π = MDP.soft(l)
			
			pnl = Z.pnl.get_pnl_mdp(seeds)

			Psτ = MDP_LHC.get_Psτ(π)
			Usτ = MDP_LHC.get_Usτ(π)

			A = MDP_LHC.get_Asa(pnl, π)
		#	Ã = A / A.pow(2).mean(dim=[0,1,2,3],keepdims=True).sqrt()

			Ã = (A - A.mean()) / A.std()

		return {
			'l':l,
			'π':π,
			'Ã':Ã,
			#
			'Psτ':Psτ,
			'Usτ':Usτ,
		}

	#	==========================================

	@staticmethod
	def get_new(use, Z, seeds):

		with torch_train(use.policy):
			l = use.forward_Tclose()
			π = MDP.soft(l)

		return {
			'l':l,
			'π':π,
		}

	def __init__(self, command, parameters):

		assert command in ['start', 'continue', 'one']

		self.one = command == 'one'

		self.z_train = Z('train')
		self.z_test  = Z('test' )

		p = {
			**{
				'lr' : '1e-5',
				#
				'C' : '64',
				'K' : '3',
				#
				'ɑ' : '0.3',
				'ß' : '0.1',
			},
			**parameters,
		}

		print(p)

		#	======= Train =======
		self.C = int(p['C'])
		self.K = int(p['K'])
		#
		self.ɑ = float(p['ɑ'])
		self.ß = float(p['ß'])

		#	=======  Net  =======
		self.policy = LHC.load('0' if command=='start' else 'A')
		self.adam = AdamW(
			filter(lambda p: p.requires_grad, self.policy.parameters()), 
			lr=float(p['lr'])
		)

		#	=====================
		
		self.test_perf = Test_LHC(self.policy, bsize=512)
		self.old_stats = OldStatistics(self.policy)
		self.new_stats = NewStatistics([
			'𝓛PG', '𝓛H',
			'magnitude', 'weightmax', 'step Max',
		])
		self.total_majs = 0

		print(VERT('[OK] Build PPO'))

	#	=============================================

	def 𝓛PG(πold, πnew, Psτ, Usτ, Ã, ɑ):
		Psaτ = πold * (Psτ*(1-ɑ)+(ɑ)*Usτ)[:,:,:,None]
		return -( Psaτ * πnew.clamp(1e-8).log() * Ã ).sum()

	def 𝓛H(πold, πnew, Psτ, Usτ, ɑ, ß):
		Psτ = (Psτ*(1-ɑ)+(ɑ)*Usτ)
		return - ß*(Psτ * entropy(πnew)).sum()

	#	=============================================

	def train(self):

		#	--- Données & old ---
		seeds = self.z_train.get_seeds(self.C)
		use = UseLHC(self.policy, self.z_train, seeds)
		old = PPO.get_old(use, self.z_train, seeds)

		#	--- statistiques ---
		self.old_stats.add(old)
		self.new_stats.new()

		if self.one:
			record = [old['π'][:,:,:].cpu().detach().numpy()]
		
		for _ in range(self.K):

			#	--- new ---
			new = PPO.get_new(use, self.z_train, seeds)

			if self.one:
				record += [new['π'][:,:,:].cpu().detach().numpy()]

			#	--- 𝓛 ---
			𝓛PG = PPO.𝓛PG(old['π'], new['π'], old['Psτ'], old['Usτ'], old['Ã'], self.ɑ)
			𝓛H  = PPO.𝓛PG(old['π'], new['π'], old['Psτ'], old['Usτ'], self.ɑ, self.ß)

			𝓛 = 𝓛PG + 𝓛H

			#	--- update() ---
			befor_weights = self.policy.all_weights()
			self.adam.zero_grad()
			𝓛.backward()
			torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
			self.adam.step()
			after_weights = self.policy.all_weights()

			#	--- statistiques ---
			self.new_stats.add({
				'𝓛PG' : 𝓛PG.item(),
				'𝓛H'  : 𝓛H .item(),
				#
				'magnitude' : self.policy.magnitude(),
				'weightmax' : self.policy.weightmax(),
				'step Max'  : (after_weights-befor_weights).abs().max().item(),
			})

			self.total_majs += 1

		if self.one:
			old = PPO.get_old(use, self.z_train, seeds)
			record += [old['π'][:,:,:].cpu().detach().numpy()]
			
			fig, ax = plt.subplots(4,2)

			for b in range(2):
			#
				for i,l in list(enumerate(record))[::-1]:
					what = int(i>0)+int(i==len(record)-1)
					ax[0][b].plot(l[b,:,0,0], ['-x', 'x', '-x'][what], color=['green', 'lime', 'blue'][what])
					ax[1][b].plot(l[b,:,1,0], ['-x', 'x', '-x'][what], color=['red', 'brown', 'black'][what])
				ax[0][b].set_ylim(0, 1)
				ax[1][b].set_ylim(0, 1)

				ax[2][b].plot(old['Ã'][b,:,0,0].detach().cpu().numpy(), '-x', color='green')
				ax[2][b].plot(old['Ã'][b,:,0,1].detach().cpu().numpy(), '-x', color='lime')
				ax[3][b].plot(old['Ã'][b,:,1,0].detach().cpu().numpy(), '-x', color='red')
				ax[3][b].plot(old['Ã'][b,:,1,1].detach().cpu().numpy(), '-x', color='brown')
					
				ax[2][b].plot([0, Tclose-1], [0.0, 0.0], color='black')
				ax[3][b].plot([0, Tclose-1], [0.0, 0.0], color='black')

				ax[0][b].grid(True)
				ax[1][b].grid(True)
				ax[2][b].grid(True)
				ax[3][b].grid(True)
		
			plt.show()
			exit()

	def test(self):
		self.test_perf.step()

	def __str__(self):
		return f'{self.policy.NAME} its={self.total_majs:3_} {self.old_stats} {self.test_perf}'

	def end(self):
		self.old_stats.plot()
		self.new_stats.plot()
		self.test_perf.plot()
		plt.show()