"""Neutral flight shape. python -I 02_neutral.py <work_dir> [levels]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rig, suit, inflate, weights
w = sys.argv[1]; lv = tuple(int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,2,4').split(','))
d = np.load(w + '/body.npz'); P = rig.fly_neutral(); B = suit.Body(d, P)
g = suit.smooth_pattern(suit.pattern(P, B), B, 40)
X, S = inflate.inflate(g, B.field, lv)
I1, n1 = suit.index_maps(1); k = lv[-1]
X1 = np.zeros((n1, 3))
for q in I1: X1[I1[q]] = X[S.I[q]][::k, ::k]
W = weights.suit_weights(X1, d, P)
F, T = suit.faces(S.I)
np.savez(w + '/neutral.npz', v=X, f=F, t=T, k=k, W=W, v1=X1, **{'g_' + q: v for q, v in g.items()})
np.savez(w + '/posed.npz', v=B.v, f=B.f)
print('neutral saved', len(X))
