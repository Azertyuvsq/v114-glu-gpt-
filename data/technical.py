from etc import *
from config import *

from data.ohlcv import OHLCV

class INDICATEUR:
	NAME = None
	def haut(df, I): NotImplemented
	def bas (df, I): NotImplemented

class INDICATEUR_RELATIF(INDICATEUR):
	NAME = None
	def haut(df, I): return ema(df['Close'], I*1)
	def bas (df, I): return ema(df['Close'], I*1)

class INDICATEUR_STATIQUE(INDICATEUR):
	def bas (df, I): return df['Close']*0+1

########################################################################

#	====================

class IND_High(INDICATEUR_RELATIF):
	NAME = 'High'
	def haut(df, I): return df['High'].rolling(window=I).max()

class IND_Low(INDICATEUR_RELATIF):
	NAME = 'Low'
	def haut(df, I): return df['Low'].rolling(window=I).min()

#	-------

class IND_Ema1(INDICATEUR_RELATIF):
	NAME = 'Ema1'
	def haut(df, I): return ema(df['Open'], I*1)

class IND_Ema9(INDICATEUR_RELATIF):
	NAME = 'Ema9'
	def haut(df, I): return ema(df['Close'], I*9)

class IND_Ema20(INDICATEUR_RELATIF):
	NAME = 'Ema20'
	def haut(df, I): return ema(df['Close'], I*20)

class IND_Ema50(INDICATEUR_RELATIF):
	NAME = 'Ema50'
	def haut(df, I): return ema(df['Close'], I*50)

class IND_Ema100(INDICATEUR_RELATIF):
	NAME = 'Ema100'
	def haut(df, I): return ema(df['Close'], I*100)

class IND_Ema200(INDICATEUR_RELATIF):
	NAME = 'Ema200'
	def haut(df, I): return ema(df['Close'], I*200)

#	------

class IND_Ema1_Ema9(INDICATEUR_RELATIF):
	NAME = 'Ema1_Ema9'
	def haut(df, I): return ema(df['Close'], I*1) - ema(df['Close'], I*9)

class IND_Ema9_Ema20(INDICATEUR_RELATIF):
	NAME = 'Ema9_Ema20'
	def haut(df, I): return ema(df['Close'], I*9) - ema(df['Close'], I*20)

#	------

class IND_Boolinger_Upper(INDICATEUR_RELATIF):
	NAME = 'Upper'
	def haut(df, I): return df['Close'].rolling(window=14*I).mean() + 2*df['Close'].rolling(window=14*I).std()

class IND_Boolinger_Lower(INDICATEUR_RELATIF):
	NAME = 'Lower'
	def haut(df, I): return df['Close'].rolling(window=14*I).mean() - 2*df['Close'].rolling(window=14*I).std()

#	------

class IND_Jaw(INDICATEUR_RELATIF):
	NAME = 'Jaw'
	def haut(df, I): return ta.sma(df['Close'], length=I*13).shift(I*8)

class IND_Teeth(INDICATEUR_RELATIF):
	NAME = 'Teeth'
	def haut(df, I): return ta.sma(df['Close'], length=I*8 ).shift(I*5)

class IND_Lips(INDICATEUR_RELATIF):
	NAME = 'Lips'
	def haut(df, I): return ta.sma(df['Close'], length=I*5 ).shift(I*3)

#	====================

class IND_Vol9(INDICATEUR_STATIQUE):
	NAME = 'Vol9'
	def haut(df, I): return ema(df['vol B'], I*9)
	def bas (df, I): return ema(df['vol B'], I*1)

class IND_Vol20(INDICATEUR_STATIQUE):
	NAME = 'Vol20'
	def haut(df, I): return ema(df['vol B'], I*20)
	def bas (df, I): return ema(df['vol B'], I*1)

#	----------

class IND_VO(INDICATEUR_STATIQUE):
	NAME = 'VO'
	def haut(df, I):
		ma_fast = df['vol B'].rolling(window=14*I).mean()
		ma_slow = df['vol B'].rolling(window=28*I).mean()
		return (ma_fast - ma_slow) / ma_slow

class IND_CMF(INDICATEUR_STATIQUE):
	NAME = 'CMF'
	def haut(df, I):
		mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
		mf_volume = mf_multiplier * df['vol B']
		CMF = mf_volume.rolling(window=20).sum() / df['vol B'].rolling(window=20).sum()
		return ema(CMF, I)

#	====================

class IND_Macd(INDICATEUR_RELATIF):
	NAME = 'Macd'
	def haut(df, I):
		ema12 = ema(df['Close'], 12*I)
		ema26 = ema(df['Close'], 26*I)
		return ema12 - ema26

class IND_Sign(INDICATEUR_RELATIF):
	NAME = 'Sign'
	def haut(df, I):
		ema12 = ema(df['Close'], 12*I)
		ema26 = ema(df['Close'], 26*I)
		macd = ema12 - ema26
		return ema(macd, 9*I)

class IND_Hist(INDICATEUR_RELATIF):
	NAME = 'Hist'
	def haut(df, I):
		ema12 = ema(df['Close'], 12*I)
		ema26 = ema(df['Close'], 26*I)
		macd = ema12 - ema26
		sign = ema(macd, 9*I)
		return macd - sign

#	------

class IND_Atr(INDICATEUR_RELATIF):
	NAME = 'Atr'
	def haut(df, I):
		high  = ema(df['High'], I)
		low   = ema(df['Low'], I)
		close = ema(df['Close'], I)
		#
		tr1 = high - low
		tr2 = (high - close.shift(+I)).abs()
		tr3 = (low - close.shift(+I)).abs()
		#
		tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
		atr = tr.rolling(window=14*I, min_periods=14*I).mean()
		#
		return atr

#	====================

class IND_Osci_k(INDICATEUR_STATIQUE):
	NAME = 'Osci_k'
	def haut(df, I):
		#
		low_min = df['Low'].rolling(window=14*I).min()
		high_max = df['High'].rolling(window=14*I).max()

		k = 100 * (ema(df['Close'],I) - low_min) / (high_max - low_min)
		d = k.rolling(window=3*I).mean()

		return k

class IND_Osci_d(INDICATEUR_STATIQUE):
	NAME = 'Osci_d'
	def haut(df, I):
		#
		low_min = df['Low'].rolling(window=14*I).min()
		high_max = df['High'].rolling(window=14*I).max()

		k = 100 * (ema(df['Close'],I) - low_min) / (high_max - low_min)
		d = k.rolling(window=3*I).mean()

		return d

#	====================

class IND_KDJ_k(INDICATEUR_STATIQUE):
	NAME = 'KDJ %K'
	def haut(df, I):
		#
		low_min = df['Low'].rolling(window=9*I, min_periods=1*I).min()
		high_max = df['High'].rolling(window=9*I, min_periods=1*I).max()
		rsv = (ema(df['Close'],I) - low_min) / (high_max - low_min) * 100
		#
		k = rsv.ewm(alpha=1/(3*I), adjust=False).mean()
		#
		return k

class IND_KDJ_d(INDICATEUR_STATIQUE):
	NAME = 'KDJ %D'
	def haut(df, I):
		low_min = df['Low'].rolling(window=9*I, min_periods=1*I).min()
		high_max = df['High'].rolling(window=9*I, min_periods=1*I).max()
		rsv = (ema(df['Close'],I) - low_min) / (high_max - low_min) * 100
		#
		k = rsv.ewm(alpha=1/(3*I), adjust=False).mean()
		d = k.ewm(alpha=1/(3*I), adjust=False).mean()
		#
		return d

class IND_KDJ_j(INDICATEUR_STATIQUE):
	NAME = 'KDJ %J'
	def haut(df, I):
		low_min = df['Low'].rolling(window=9*I, min_periods=1*I).min()
		high_max = df['High'].rolling(window=9*I, min_periods=1*I).max()
		rsv = (ema(df['Close'],I) - low_min) / (high_max - low_min) * 100
		#
		k = rsv.ewm(alpha=1/(3*I), adjust=False).mean()
		d = k.ewm(alpha=1/(3*I), adjust=False).mean()
		j = 3 * k - 2 * d
		#
		return j

#	====================

########################################################################

class TECHNICAL:

	indicateurs = [
		#	===
	#	IND_High,
	#	IND_Low,
		#
		IND_Ema1,
		IND_Ema9,
	#	IND_Ema20,
	#	IND_Ema50,
	#	IND_Ema100,
	#	IND_Ema200,
		#	-
	#	IND_Ema1_Ema9,
		IND_Ema9_Ema20,
		#	-
	#	IND_Boolinger_Upper,
	#	IND_Boolinger_Lower,
		#	-
	#	IND_Jaw,
	#	IND_Teeth,
	#	IND_Lips,
		#	===
		IND_Vol9,
	#	IND_Vol20,
		#
	#	IND_VO,
		#	-
	#	IND_CMF,
		#	===
	#	IND_Macd,
	#	IND_Sign,
		IND_Hist,
		#	-
	#	IND_Atr,
		#	===
	#	IND_Osci_k,
	#	IND_Osci_d,
		#	===
	#	IND_KDJ_k,
	#	IND_KDJ_d,
	#	IND_KDJ_j,
	]

	IN = len(indicateurs)

	BON_DEPART = 10_000

	def __init__(self):

		self.hauts = {
			m : pd.read_parquet(f'tmp/TECHNICAL/{m}_haut.parquet', engine='pyarrow')
			for m in ms
		}

		self.bas = {
			m : pd.read_parquet(f'tmp/TECHNICAL/{m}_bas.parquet', engine='pyarrow')
			for m in ms
		}

		#	================

		self.cu_haut = {
			m : cutensor(np.array(self.hauts[m]))
			for m in ms
		}

		self.cu_bas = {
			m : cutensor(np.array(self.bas[m]))
			for m in ms
		}

		#	================

		self.time_seeds = OHLCV.add_coerce_datetime(
			pd.read_parquet(f'tmp/TECHNICAL/time_seeds.parquet', engine='pyarrow')
		)

		#	Building seeds
		Open_time = cutensor(np.array(self.time_seeds['Open time']), dtype=torch.int64)
		to1m = torch.div(Open_time, 60000, rounding_mode='floor')
		seeds = (to1m - to1m[0]).to(torch.int32)
		self.seeds = seeds[self.BON_DEPART:-Tclose-1]

		print(f'Les graines : {self.seeds}')

		assert torch.all((self.seeds[1:] - self.seeds[:-1]) == +1)

	def get_tokens(self, seeds, m, N):
		haut = torch_dynamic_index(data=self.cu_haut[m], t=seeds, N=N, pas=interval[m])
		bas  = torch_dynamic_index(data=self.cu_bas [m], t=seeds, N=N, pas=interval[m])
		return haut / bas

	def printing(self):
		for m in ms:
			print(TITRE(f'{m}'))
			print(self.hauts[m])

	##############################################################

	@staticmethod
	def command_make():

		os.system('rm tmp/TECHNICAL/*')

		dfs = OHLCV().load()

		print(VERT("[OK] Loaded OHLCV DataFrames !"))

		#########################

		instructions = [
			(m, ind)
			for m in ms
				for ind in TECHNICAL.indicateurs
		]

		hauts = {m:{ind.NAME:None for ind in TECHNICAL.indicateurs} for m in ms}
		bass  = {m:{ind.NAME:None for ind in TECHNICAL.indicateurs} for m in ms}

		def fonction(_hauts, _bass, m, name, haut, bas):
			_hauts[m][name] = haut
			_bass [m][name] = bas

		with ThreadPoolExecutor() as executor:
			results = list(executor.map(
				lambda m_ind: fonction(
					hauts, bass,
					m_ind[0], m_ind[1].NAME,
					m_ind[1].haut(df=dfs[MRK], I=interval[m_ind[0]]),
					m_ind[1].bas (df=dfs[MRK], I=interval[m_ind[0]]),
				),
				instructions
			))

		print(VERT("[OK] Teachnical features computed !"))

		#########################

		with ThreadPoolExecutor() as executor:
			datas = list(
				executor.map(
					lambda m: pd.DataFrame(
						hauts[m]
					).to_parquet(f'tmp/TECHNICAL/{m}_haut.parquet', index=False),
					
					[m for m in ms]
				)
			)

		print(VERT("[OK] Hauts !"))

		with ThreadPoolExecutor() as executor:
			datas = list(
				executor.map(
					lambda m: pd.DataFrame(
						bass[m]
					).to_parquet(f'tmp/TECHNICAL/{m}_bas.parquet', index=False),
					
					[m for m in ms]
				)
			)

		print(VERT("[OK] Bas !"))

		#########################

		pd.DataFrame({
			'Open time' : dfs[MRK]['Open time'],
			'open datetime' : dfs[MRK]['open datetime'],
		}).to_parquet(f'tmp/TECHNICAL/time_seeds.parquet', index=False)

		print(VERT("[OK] Seeds build !"))

	@staticmethod
	def command_verif():
		th = TECHNICAL()

		for m in ms:
			for f in range(len(TECHNICAL.indicateurs)):
				assert (~th.cu_haut[m][TECHNICAL.BON_DEPART:, f].isnan()).all(), (m,f.NAME)
				assert (~th.cu_bas [m][TECHNICAL.BON_DEPART:, f].isnan()).all(), (m,f.NAME)

		print(VERT("[OK] Aucun NAN !"))

	@staticmethod
	def command_print():
		th = TECHNICAL()
		th.printing()

if __name__ == "__main__":
	TECHNICAL.command_make()
	TECHNICAL.command_verif()
	TECHNICAL.command_print()