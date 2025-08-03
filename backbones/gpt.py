from backbones.etc import *

class GluLinNorm(nn.Module):
	def __init__(self, d0, d1):
		super().__init__()

		self.lin = SimpleLinear(d0, d1+d1)
		self.rms = nn.LayerNorm(d1)
		self.d1 = d1

	def forward(self, x):
		u,v = torch.split(self.lin(x), [self.d1, self.d1], dim=-1)
		a = F.gelu(u) * v
		return self.rms(a)

###################################################################

class GeGLU(nn.Module):
	def __init__(self, d, k):
		super().__init__()
		
		self.uv = GluLinNorm(d,d*k)#SimpleLinear(d, d*k + d*k)
		self.b = SimpleLinear(d*k, d)

		self.d, self.k = d, k
		
	def forward(self, src):
		a = self.uv(src)
	#	u,v = torch.split(uv, [self.d*self.k, self.d*self.k], dim=-1)
	#	a = F.gelu(u) / 0.58 * v
		return self.b(a)

###################################################################

class Att(nn.Module):
	def __init__(self, d, h, k):
		super().__init__()

		self.Wq  = GluLinNorm(d,d*k)#SimpleLinear(d, d*k)
		self.Wkv = GluLinNorm(d,d*k+d*k)#SimpleLinear(d, d*k + d*k)
		self.Wo  = SimpleLinear(k*d, d)

		assert (d*k) % h == 0
		
		self.d, self.h, self.k = d, h, k
		self.dh = int(d*k/h)

	def heads(self, x):
		x = x.reshape(x.size(0), x.size(1), self.h, int(x.size(-1)/self.h))
		x = x.permute(0, 2, 1, 3)
		return x

	def forward(self, query, memory, mask):
		
		#
		q = self.Wq(query)
		kv = self.Wkv(memory)
		k,v = torch.split(kv, [self.d*self.k, self.d*self.k], dim=-1)
		
		#
		q, k, v = self.heads(q), self.heads(k), self.heads(v)

		#
		s = q @ k.transpose(-1, -2) / q.size(-1)**.5
		
		assert not torch.isnan(s).any()
		assert torch.isfinite(s).all()
		
		s = s.masked_fill(~mask[None,None,:,:], float('-inf'))
		
		#	LSE
	#	a = torch.exp(s - torch.log(torch.exp(s).sum(-1,keepdim=True)))
		a = F.softmax(s - s.max(-1,keepdim=True).values, -1)

		#
		o = (a @ v)

		#
		o = o.permute(0, 2, 1, 3) #[B,S,H,dh]
		o = o.reshape(o.size(0), o.size(1), o.size(2)*o.size(3))
		o = self.Wo(o)
		return o

#########################################################

class GPT(nn.Module):
	def __init__(self, Le, Ld, d, h, katt, kff):
		super().__init__()

		self.Le, self.Ld, self.d, self.h, self.katt, self.kff = Le, Ld, d, h, katt, kff

		#	--- encodeur ---
		self.e_self = nn.ModuleList([Att(d=d, h=h, k=katt) for _ in range(Le)])
		self.e_ffns = nn.ModuleList([GeGLU(d=d, k=kff)    for _ in range(Le)])
		self.e_ln0 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Le)])
		self.e_ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Le)])

		#	--- decodeur ---
		self.d_causal= nn.ModuleList([Att(d=d, h=h, k=katt) for _ in range(Ld)])
		self.d_cross = nn.ModuleList([Att(d=d, h=h, k=katt) for _ in range(Ld)])
		self.d_ffns  = nn.ModuleList([GeGLU(d=d, k=kff)    for _ in range(Ld)])
		#
		self.d_ln0 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Ld)])
		self.d_ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Ld)])
		self.d_ln2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(Ld)])

	def forward(self, src, tgt, enc_mask, dec_causal_mask, dec_cross_mask):

		#	encodeur
		for l in range(self.Le):
			src = self.e_ln0[l]( src + self.e_self[l](query=src, memory=src, mask=enc_mask) )
			src = self.e_ln1[l]( src + self.e_ffns[l](src=src)                              )

		mem = src

		#	decodeur
		for l in range(self.Ld):
			tgt = self.d_ln0[l]( tgt + self.d_causal[l](query=tgt, memory=tgt, mask=dec_causal_mask) )
			tgt = self.d_ln1[l]( tgt + self.d_cross [l](query=tgt, memory=mem, mask=dec_cross_mask)  )
			tgt = self.d_ln2[l]( tgt + self.d_ffns  [l](src=tgt)                                     )

		return tgt