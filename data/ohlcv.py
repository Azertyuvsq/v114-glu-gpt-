from etc import *
from config import *

class BITGET:
	interval_1m_en_ms = 1*60*1000 # 1 minute = 60 secondes * 1000 millisecondes
	MAX = 200
	PER = 20

	MODE_HISTORICAL = 'history-candles'
	MODE_ACCURATE   = 'candles'

	@staticmethod
	async def fetch_candles(session, symbol: str, end_time: int, MODE:str):
		params = {
			'symbol': symbol,
			'granularity': '1m',
			'productType': "usdt-futures",
			'limit': BITGET.MAX,
			'endTime': end_time,
		}
		
		delay = 1.0
		attempt = 0
		while attempt < 1000000:
			try:
				async with session.get("https://api.bitget.com/api/v2/mix/market/" + MODE, params=params) as response:
					if response.status == 200:
						data = await response.json()
						return {'symbol': symbol, 'data': data["data"]}
					else:
						if response.status == 429:
							pass
						await asyncio.sleep(delay)
			except Exception as e:
				pass
			
			attempt += 1
			print(f"Attempt {attempt} failed for {symbol}. Retrying in {delay} seconds...")
			await asyncio.sleep(random.uniform(delay, delay * 2))  # Backoff exponentiel avec un délai aléatoire entre 3 et 6 secondes
		
		print(f"Failed to fetch data for {symbol} after {1000000} attempts.")
		return None

	@staticmethod
	async def rate_limited_fetch(session, symbol: str, end_time: int, semaphore: asyncio.Semaphore, MODE):
		async with semaphore:
			return await BITGET.fetch_candles(session, symbol, end_time, MODE)

	@staticmethod
	async def main_get_bitget_gather(markets, T, MODE):
		now_ms = 1000 * int(time.time())
		async with aiohttp.ClientSession() as session:
			semaphore = asyncio.Semaphore(BITGET.PER)
			
			tasks = []
			for mrk in markets:
				for k in list(range(1+T//BITGET.MAX))[::-1]:
					end = now_ms - k*BITGET.MAX * BITGET.interval_1m_en_ms,
					task = BITGET.rate_limited_fetch(session, mrk, end, semaphore, MODE)
					tasks.append(task)
			
			results = await async_tqdm.gather(*tasks, total=len(tasks), desc="Fetching Candles")
			
			return results

	@staticmethod
	def get_now_bitget_1m(markets, T, MODE):

		results = asyncio.run(BITGET.main_get_bitget_gather(markets, T, MODE))

		#	Results
		lignes = {mrk:[] for mrk in markets}
		for res in results:
			lignes[res['symbol']] += res['data']

		columns = {
			"Open time" : int,
			"Open"  : float,
			"High"  : float,
			"Low"   : float,
			"Close" : float,
			"vol B" : float,
			"vol Q" : float,
		}
		
		return {
			mrk : pd.DataFrame(lignes[mrk], columns=columns)
				.astype(columns)
				.sort_values("Open time")  # <= TRIE PAR TIMESTAMP
				.drop_duplicates("Open time")  # <= ÉVITE LES DOUBLONS
				.iloc[-T:]
				.reset_index(drop=True)

			for mrk in markets
		}

#############################################################################################

class OHLCV:

	@staticmethod
	def timestamps_are_equal(dfs:list, colname='timestamp'):
		reference = dfs[0][colname].reset_index(drop=True)
		for df in dfs[1:]:
			if not reference.equals(df[colname].reset_index(drop=True)):
				return False
		return True

	@staticmethod
	def add_coerce_datetime(df):
		df['open datetime'] = pd.to_datetime(df['Open time'], unit='ms', errors='coerce') \
			.dt.tz_localize('UTC') \
			.dt.tz_convert('Europe/Paris')
		return df

	def __init__(self):
		
		self.files = {
			market : f'tmp/OHLCV/{market}.parquet' for market in list_Markets
		}

	def make(self):
		for mrk in list_Markets:
			pd.DataFrame({
				'Open time'    : pd.Series([], dtype='int64'),
				'open datetime': pd.Series([], dtype='datetime64[ns, UTC]'),
				'Open' : pd.Series([], dtype='float64'),
				'High' : pd.Series([], dtype='float64'),
				'Low'  : pd.Series([], dtype='float64'),
				'Close': pd.Series([], dtype='float64'),
				'vol B': pd.Series([], dtype='float64'),
				'vol Q': pd.Series([], dtype='float64'),
			}).to_parquet(self.files[mrk], index=False)

	def make_csvs(self):
		dfs = self.load()
		for mrk, df in dfs.items():
			df.to_csv(f'tmp/csv/{mrk}.csv', index=False)

	def save(self, dfs):
		for mrk, df in dfs.items():
			df.to_parquet(self.files[mrk], engine='pyarrow', index=False)

	def load(self):
		return {
			mrk : OHLCV.add_coerce_datetime(pd.read_parquet(file, engine='pyarrow'))
			for mrk, file in self.files.items()
		}

	def __str__(self):
		return '\n'.join(lmap(lambda kv:kv[0]+':\n'+str(kv[1]), self.load().items()))

	def get_last_time(self):
		dfs = self.load()
		self._verif_timestamps_are_equal()
		return dfs[list_Markets[0]]['open datetime'].iloc[-1]

	def push(self, news):
		dfs = self.load()
		new_dfs = {
			mrk : pd.concat([df, news[mrk]], axis=0, ignore_index=True)
			for mrk,df in dfs.items()
		}
		self.save(new_dfs)
		self.verif()

	def remove_lasts(self, nb):
		self.save({
			mrk : df.iloc[:-nb] for mrk,df in self.load().items()
		})

	#	-----------------

	def _verif_timestamps_are_equal(self):
		assert OHLCV.timestamps_are_equal(list(self.load().values()), 'open datetime')

	def _verif_continue(self):
		diffs = self.load()[list_Markets[0]]['open datetime'].diff().dropna()
		assert (diffs == pd.Timedelta(minutes=1)).all(), "Trous, Donc faut recree tout"

	def _sortDB(self):
		dfs = self.load()
		dfs = {

			mrk : df                                                     \
				.sort_values(by='open datetime', ascending=True)        \
				.drop_duplicates(subset=['open datetime'], keep='last')

			for mrk,df in dfs.items()
		}
		self.save(dfs)

	def _interpolate(self):
		dfs = self.load()

		new_dfs = {}

		for mrk,df in dfs.items():
			# Masque des lignes où `close` est une répétition
			close_repeated = df['Close'] == df['Close'].shift(1)
			count = close_repeated.sum()
			print(JAUNE(f'Interpolation sur {count} lignes où `close` est répété'))

			# Colonnes à interpoler SI 'Close' est répété
			cols_to_interpolate = ['Open', 'High', 'Low', 'Close', 'vol B', 'vol Q']

			for col in cols_to_interpolate:
				# Remplacer par NaN uniquement sur les lignes où close est répété
				df.loc[close_repeated, col] = pd.NA

			# Interpolation linéaire dans toutes les colonnes nécessaires
			df[cols_to_interpolate] = df[cols_to_interpolate].interpolate(method='linear', limit_direction='both')

			new_dfs[mrk] = df

		self.save(new_dfs)

	def verif(self):
		self._sortDB()
		self._interpolate()
		self._verif_timestamps_are_equal()
		self._verif_continue()

	@staticmethod
	def get_new(T, MODE):
		#
		dfs = BITGET.get_now_bitget_1m(markets=list_Markets, T=T, MODE=MODE)
		#
		return {
			mrk : OHLCV.add_coerce_datetime(df)
			for mrk,df in dfs.items()
		}

	#############################################

	@staticmethod
	def command_make():
		db = OHLCV()
		db.make()

	@staticmethod
	def command_assure(T):
		db = OHLCV()

		ohlcv = OHLCV.get_new(T, MODE=BITGET.MODE_HISTORICAL)
		db.push(ohlcv)

	@staticmethod
	def command_fillnow():
		db = OHLCV()

		now = pd.Timestamp.utcnow()
		last = db.get_last_time()

		delta = int( (now-last).total_seconds() // 60) + 1 + 1 #to remove last, and be sure it have enought
		
		if delta > 0:
			news = OHLCV.get_new(delta, MODE=BITGET.MODE_ACCURATE)
			db.remove_lasts(1)
			db.push(news)
			#
			print(JAUNE(f'New lines : {delta - 1}'))
		else:
			print(VERT('Tout est à jour'))

	@staticmethod
	def command_verif():
		db = OHLCV()
		db.verif()

	@staticmethod
	def command_plot():
		db = OHLCV()
		#
		dfs = db.load()
		#
		fig, ax = plt.subplots(max([2,len(list_Markets)]))
		for i,mrk in enumerate(list_Markets):
			ax[i].plot(dfs[mrk]['Close'])
			ax[i].set_title(mrk)
		plt.show()

	@staticmethod
	def command_print():
		db = OHLCV()
		print(db)

if __name__ == "__main__":
#	OHLCV.command_make()
#	OHLCV.command_assure(T=1_000_000)

	OHLCV.command_fillnow()
	OHLCV.command_verif()
	OHLCV.command_plot()
	OHLCV.command_print()