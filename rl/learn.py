#! /usr/bin/python3

from _all import *

class Learn:
	def __init__(self, command, parameters):
		raise NotImplementedError

	def train(self):
		raise NotImplementedError

	def test(self):
		raise NotImplementedError

	def __str__(self):
		raise NotImplementedError

	def end(self):
		raise NotImplementedError

	def mainloop(self):

		try:
			chrono_desc = Chrono(0.30)
			chrono_test = Chrono(10.0)
			chrono_save = Chrono(10.0)

			bar = TimeBar()

			while True:

				self.train()

				if chrono_test.its_time() or bar.ep == 0:
					self.test()
					chrono_test.restart()

				#	--- Bar ---
				if chrono_desc.its_time():
					bar.update(str(self) + f' next:{int(chrono_test.left())}s')

				if chrono_save.its_time():
					self.policy.save('A')

				#
				bar.lp()

		except KeyboardInterrupt:
			bar.end()
			print('[.] Fin')

		self.end()