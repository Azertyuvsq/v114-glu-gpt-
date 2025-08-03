from backbones.etc import *

class Unique(nn.Module):
	def __init__(self, d, ka, kf, h):
		super().__init__()

		self.d, self.h, self.ka, self.kf = d, h, ka, kf

		self.q = SimpleLinear(d, d*ka)
		self.kv = SimpleLinear(d, d*ka + d*kf)
	#	self.o = SimpleLinear(d*ka, d)
		self.b = SimpleLinear(d*kf, d)

	def heads(self, x):
		x = x.reshape(x.size(0), x.size(1), self.h, int(x.size(-1)/self.h))
		x = x.permute(0, 2, 1, 3)
		return x

	def forward(self, query, memory, mask):
		
		#	QUKV
	#	qu = self.qu(query)
		q = self.q(query)
		kv = self.kv(memory)
	#	q,u = torch.split(qu, [self.d*self.ka, self.d*self.kf], dim=-1)
		k,v = torch.split(kv, [self.d*self.ka, self.d*self.kf], dim=-1)
		
		#	Attention
		q, k, v = self.heads(q), self.heads(k), self.heads(v)
		s = q @ k.transpose(-1, -2) / q.size(-1)**.5
		s = s.masked_fill(~mask[None,None,:,:], float('-inf'))
	#	a = F.softmax(s - s.max(-1,keepdim=True).values, -1)
		a = F.gumbel_softmax(s, tau=1, hard=False, dim=-1)


		#	Value
		o = a @ v
		o = o.permute(0, 2, 1, 3) #[B,S,H,dh]
		o = o.reshape(o.size(0), o.size(1), o.size(2)*o.size(3))
	#	o = self.Wo(o)

		#	Up
		a = (F.gelu(o) / 0.58)# * u

		#	out
		return self.b(a)

class UNIQUE(nn.Module):
	def __init__(self, Le, Ld, d, h, ka, kf):
		super().__init__()

		self.Le, self.Ld, self.d, self.h, self.ka, self.kf = Le, Ld, d, h, ka, kf

		#	--- encodeur ---
		self.e_self = nn.ModuleList([Unique(d=d, h=h, ka=ka, kf=kf) for _ in range(Le)])
		self.e_ln0 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Le)])
		self.e_lin0 = nn.ModuleList([SimpleLinear(d, d) for _ in range(Le)])

		#	--- decodeur ---
		self.d_causal= nn.ModuleList([Unique(d=d, h=h, ka=ka, kf=kf) for _ in range(Ld)])
		self.d_cross = nn.ModuleList([Unique(d=d, h=h, ka=ka, kf=kf) for _ in range(Ld)])
		#
		self.d_ln0 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Ld)])
		self.d_ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Ld)])
		#
		self.d_lin0 = nn.ModuleList([SimpleLinear(d, d) for _ in range(Ld)])
		self.d_lin1 = nn.ModuleList([SimpleLinear(d, d) for _ in range(Ld)])

	def forward(self, src, tgt, enc_mask, dec_causal_mask, dec_cross_mask):

		#	encodeur
		for l in range(self.Le):
			src = self.e_ln0[l]( self.e_lin0[l](src) + self.e_self[l](query=src, memory=src, mask=enc_mask) )
		
		mem = src

		#	decodeur
		for l in range(self.Ld):
			tgt = self.d_ln0[l]( self.d_lin0[l](tgt) + self.d_causal[l](query=tgt, memory=tgt, mask=dec_causal_mask) )
			tgt = self.d_ln1[l]( self.d_lin1[l](tgt) + self.d_cross [l](query=tgt, memory=mem, mask=dec_cross_mask)  )

		return tgt