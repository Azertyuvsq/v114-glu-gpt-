#! /usr/bin/python3

#	========================

lmap = lambda f,l: list(map(f,l))
lzip = lambda *args: list(zip(*args))
lrange = lambda *a: list(range(*a))

lkeys = lambda di: list(di.keys())
lvalues = lambda di: list(di.values())

def mul(l):
	a = 1
	for e in l: a *= e
	return a

#	=========================

import os
import sys
from sys import argv
import types
import random
import gc
import re
import time
import datetime
import pickle
from copy import deepcopy
import math
from io import StringIO

#	-- Threading & Networking ---
import requests
from concurrent.futures import ThreadPoolExecutor
from binance.spot import Spot
import ccxt
import pytz
import asyncio
import aiohttp
from aiolimiter import AsyncLimiter
from asyncio import as_completed
from asyncio import Semaphore
from tqdm.asyncio import tqdm as async_tqdm # Importation de tqdm pour asyncio

#	-- Debbug & Print --
from line_profiler import profile
from tqdm import tqdm
import pprint
import colorama
import json

#	-- Plotting --
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

#	-- Pandas & Numpy --
import pandas as pd
import numpy as np
import pandas_ta as ta

def findargv(args, name, default):
	for a in args:
		if '=' in a:
			_name, value = a.split('=')
			if _name == name:
				print(MAGENTA(f'Found {name}=`{value}`'))
				return value
	print(CYAN(f'Default {name}=`{default}`'))
	return default

ARGS = lambda *gets, args: [
	(args[1+i] if get == None else findargv(args[1:],lkeys(get)[0],lvalues(get)[0]))
	for i,get in enumerate(gets)
]

#	=========================

tonumpy = lambda t: t.detach().cpu().numpy()

def format_float(value, width=10, precision=4):
	formatted = f"{value:.{precision}g}"
	_str = f"{formatted:>{width}}"
	return _str

def format_prob(value, width=8, precision=2):
	return format_float(value, width, precision) if not -1e-3<value<1e-3 else '   ~0   '

def format_vectprob(vect):
	return f"[{','.join(lmap(format_prob,vect))}]"

pourcent = lambda x: round(100*x,1)

#	=========================

anydict = lambda dict: dict[list(dict.keys())[0]]
anylist = lambda list: list[0]

dictgather = lambda di,lst: [di[e] for e in lst]

#	=========================

ema = lambda x,K: x.ewm(com=K).mean()

#	=========================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
#
from torch import Tensor
#
from torch import cat, tensor, stack
from torch import float32, float16, int32
#
from torch.nn import Sequential as Seq, Sequential as seq
from torch.optim import Adam, AdamW, SGD
from torch.nn.parameter import UninitializedParameter
#
from torch.nn.utils import clip_grad_norm_
#
from torchinfo import summary

where = lambda x: torch.where(x, 1.0, 0.0)

#	=========================

major = torch.cuda.get_device_properties(0).major
minor = torch.cuda.get_device_properties(0).minor

os.environ['TORCH_CUDA_ARCH_LIST'] = f'{major}.{minor}'

if True:
	print("\033[92m ############ MAXIMAL OPTIMISATION ############\033[0m")
	torch.set_float32_matmul_precision('high')

debbug = False
if debbug:
	print("\033[5;91m ############ TRACKING ANNOMALYS ############\033[0m")
	torch.autograd.set_detect_anomaly(True)
if debbug:
	print("\033[5;91m ############ DEBBUGING ENABLED ############\033[0m")
	os.environ['CUDA_LAUNCH_BLOCKING']="1"
	os.environ['TORCH_USE_CUDA_DSA'] = "1"

torch.set_printoptions(linewidth=180)

#	=========================

from typing import Any

class torch_eval:
	def __init__(self, *modules):
		for module in modules: module.eval()
		self.no_grad = torch.no_grad()

	def __enter__(self):
		self.no_grad.__enter__()

	def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any):
		self.no_grad.__exit__(exc_type, exc_value, traceback)

class torch_train:
	def __init__(self, *modules):
		for module in modules: module.train()
		self.enable_grad = torch.enable_grad()
		
	def __enter__(self):
		self.enable_grad.__enter__()

	def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any):
		self.enable_grad.__exit__(exc_type, exc_value, traceback)

#	=========================

def cuimshow(img):
	plt.imshow(img.detach().cpu().numpy())
	plt.show()

#	=========================

device = 'cuda'
dtype  = float32

netparameters = lambda net: sum( p.numel() for p in net.parameters() if p.requires_grad )

#	========================

def torch_dynamic_index(data, t, N, pas):
	if N < 0:
		ar = torch.arange(start=(N)*pas + 1*pas, end=0+1, step=pas, device=device)
	else:
		ar = torch.arange(start=0, end=N*pas, step=pas, device=device)
	#
	tar = t.unsqueeze(1) + ar.unsqueeze(0)
	#
	assert torch.all(tar >= 0)
	#
	return data[tar]

#	========================

cutensor = lambda x, dtype=float32: tensor(x, device=device, dtype=dtype)

torchprobs = lambda ten, s=2: np.round(ten.cpu().detach().numpy(), s)
torchpnl   = lambda ten: torchprobs(ten, s=1)

oneflat = lambda *args: cat([a.flatten() for a in args], -1)

one_hot_argmax = lambda x, dim=-1: F.one_hot(torch.argmax(x, dim=-1),  num_classes=x.size(-1))*1.0

like1 = torch.ones_like
like0 = torch.zeros_like

#	========================

def hard_π(*l):
	return list(map(
		lambda x:one_hot_argmax(x,-1),
		l
	))

def soft_π(*l):
	return list(map(
		lambda x:F.softmax(x,-1),
		l
	))

def entropy(π):
	return -(π * π.clip(1e-10).log()).sum(-1,keepdim=True)

def KL(a,b):
	return a * (torch.log(a/b))

#	========================

np.set_printoptions(linewidth=160)

#	========================

def savepickle(obj, file):
	with open(file, 'wb') as handle:
		pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)

def openpickle(file):
	with open(file, 'rb') as handle:
		b = pickle.load(handle)
	return b

#	========================

class TimeBar:
	def __init__(self):
		self.start = time.time()
		self.pbar = tqdm()
		self.ep = self.pbar.n

	def update(self, str):
		self.pbar.set_description(str)
		self.pbar.n -= 1
		self.pbar.update()

	def lp(self):
		self.pbar.n += 1
		self.ep = self.pbar.n

	def end(self):
		self.pbar.close()

class Chrono:
	def __init__(self, seconds):
		self.start = time.time()
		self.seconds = seconds

	def restart(self):
		self.start = time.time()

	def its_time(self):
		if self.seconds < (time.time()-self.start):
			self.restart()
			return True

	def left(self):
		return self.seconds - (time.time()-self.start)

#	========================

ROUGE   = lambda s: '\033[91m'+str(s)+'\033[0m'
VERT    = lambda s: '\033[92m'+str(s)+'\033[0m'
JAUNE   = lambda s: '\033[93m'+str(s)+'\033[0m'
MAGENTA = lambda s: '\033[95m'+str(s)+'\033[0m'
CYAN    = lambda s: '\033[96m'+str(s)+'\033[0m'

ITALIQUE = lambda s: '\033[3m'+str(s)+'\033[0m'
GRIS     = lambda s: '\033[2m'+str(s)+'\033[0m'

TITRE = lambda s: '\033[1;3;4m'+str(s)+'\033[0m'
SOUSTITRE = lambda s: '\033[1;2;3m'+str(s)+'\033[0m'