#	=== MDP ===
Tclose = 12
T = Tclose

Uini = 30*100.0 #$

FEE = 0.060/100

#	=== Data ===
list_Markets = [
	'PEPEUSDT',
]
MRK = 'PEPEUSDT'

#	============

interval = {
	'1m' : 1,
	'5m' : 5,
	'15m' : 15,
}

ms = {
	'1m' : 24,
	'5m' : 8,
	'15m': 3,
}

seq = {
	'o1m'  : ms['1m'],
	'o5m'  : ms['5m'],
	'o15m' : ms['15m'],
	't1m' : Tclose,
	'pnl' : Tclose,
}

#	============

QUANTILES = 16

#	============

TEST = 30*24*60