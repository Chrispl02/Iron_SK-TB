#DoS and integred DoS with tetrahedral method

import numpy as np 
import math
import sympy as sp
from crystal import *

class TetrahedronDOS:
    
    def __init__(self, energies, tetra, tetra_w):
        energies = np.asarray(energies, float)
        if energies.ndim == 1:
            energies = energies[:, None]
        self.tetra = np.asarray(tetra)
        ev = energies[self.tetra]                                # (Nt, 4, nb)
        self.order = np.argsort(ev, axis=1)                      # permutation that order the energies in each tetrahedron
        eps = np.take_along_axis(ev, self.order, axis=1)
        w = np.asarray(tetra_w, float)
        self.w = w / w.sum()
        self.nb = eps.shape[2]
        self.e1, self.e2, self.e3, self.e4 = (eps[:, i, :] for i in range(4))

        d21 = self.e2 - self.e1
        d31 = self.e3 - self.e1
        d41 = self.e4 - self.e1
        d32 = self.e3 - self.e2
        d42 = self.e4 - self.e2
        d43 = self.e4 - self.e3
        inv = lambda x: 1.0 / np.where(x > 0, x, 1.0)        
        self.d21 = d21
        self.i21, self.i31, self.i41 = inv(d21), inv(d31), inv(d41)
        self.i32, self.i42, self.i43 = inv(d32), inv(d42), inv(d43)
        self.c1 = inv(d21 * d31 * d41)
        self.c2 = inv(d31 * d41)
        self.c2b = (d31 + d42) * inv(d32 * d42)
        self.c3 = inv(d41 * d42 * d43)

    # --
    def _evaluate(self, E, integrated, chunk=128):
        E = np.atleast_1d(np.asarray(E, float))
        out = np.zeros((len(E), self.nb))
        e1, e2, e3, e4 = self.e1, self.e2, self.e3, self.e4
        # Chunk rutine to make it faster without spending to much memory
        for s in range(0, len(E), chunk):
            x = E[s:s + chunk, None, None]                       # (ne, 1, 1)
            m1 = (x >= e1) & (x < e2)
            m2 = (x >= e2) & (x < e3)
            m3 = (x >= e3) & (x < e4)
            y = x - e2
            if integrated:
                t1 = (x - e1) ** 3 * self.c1
                t2 = self.c2 * (self.d21**2 + 3 * self.d21 * y + 3 * y**2
                                - self.c2b * y**3)
                t3 = 1.0 - (e4 - x) ** 3 * self.c3
                val = np.where(m1, t1, 0) + np.where(m2, t2, 0) \
                    + np.where(m3, t3, 0) + (x >= e4)
            else:
                # Case 1: E in [e1, e2)
                t1 = 3 * (x - e1) ** 2 * self.c1
                # Case 2: E in [e2, e3)
                t2 = self.c2 * (3 * self.d21 + 6 * y - 3 * self.c2b * y**2)
                # Case 3: E in [e3, e4)
                t3 = 3 * (e4 - x) ** 2 * self.c3
                
                val = np.where(m1, t1, 0) + np.where(m2, t2, 0) + np.where(m3, t3, 0)
            out[s:s + chunk] = np.einsum("t,etb->eb", self.w, val)
        return out

    def dos(self, E, per_band=False):
        g = self._evaluate(E, integrated=False)
        return g if per_band else g.sum(axis=1)

    def integrated_dos(self, E, per_band=False):
        n = self._evaluate(E, integrated=True)
        return n if per_band else n.sum(axis=1)

    def energy_grid(self, npts=1000, pad=0.5):
        return np.linspace(self.e1.min() - pad, self.e4.max() + pad, npts)



    @staticmethod
    def _area(u, v):
        """Área del triángulo de lados u, v (4 componentes). Solo importan cocientes de áreas."""
        uu = sum(a * a for a in u)
        vv = sum(a * a for a in v)
        uv = sum(a * b for a, b in zip(u, v))
        return 0.5 * np.sqrt(np.maximum(uu * vv - uv**2, 0.0))

    def pdos(self, E, weights, per_band=False, chunk=64):
        """DoS proyectada sobre un canal.
        weights : (Nk, nb) peso del canal en cada k y banda (mismos k que `energies`)."""
        E = np.atleast_1d(np.asarray(E, float))
        p = np.take_along_axis(np.asarray(weights, float)[self.tetra], self.order, axis=1)
        p1, p2, p3, p4 = (p[:, i, :] for i in range(4))          # weights in order: e1<=e2<=e3<=e4
        e1, e2, e3, e4 = self.e1, self.e2, self.e3, self.e4
        out = np.zeros((len(E), self.nb))
        for s in range(0, len(E), chunk):
            x = E[s:s + chunk, None, None]
            m1 = (x >= e1) & (x < e2) # Case 1: E in [e1, e2)
            m2 = (x >= e2) & (x < e3) # Case 2: E in [e2, e3)
            m3 = (x >= e3) & (x < e4) # Case 3: E in [e3, e4)
            y = x - e2

            # Case 1: isosurface with corners in the edges 1-j
            x2, x3, x4 = (x - e1) * self.i21, (x - e1) * self.i31, (x - e1) * self.i41
            pb1 = p1 + ( (p2-p1)*x2 + (p3-p1)*x3 + (p4-p1)*x4 ) / 3
            g1 = 3 * (x - e1) ** 2 * self.c1

            # Case 3: isosurface with corners in the edges 4-j
            y1, y2, y3 = (e4- x) * self.i41, (e4 - x) * self.i42, (e4 - x) * self.i43
            pb3 = p4 + ( (p1-p4)*y1 + (p2-p4)*y2 + (p3-p4)*y3) / 3
            g3 = 3 * (e4 - x) ** 2 * self.c3

            # Case 2:  Quadrilateral A(13) B(14) C(24) D(23), centroid per area
            a = (x - e1) * self.i31
            b = (x - e1) * self.i41
            c = (x - e2) * self.i42
            d = (x - e2) * self.i32

            z = np.zeros_like(a)

            A = [1 - a, z, a, z]
            B = [1 - b, z, z, b]
            C = [z, 1 - c, z, c]
            D = [z, 1 - d, d, z]
            
            sub = lambda P, Q: [q - r for q, r in zip(P, Q)]
            S1 = self._area(sub(B, A), sub(C, A))                # triangle ABC
            S2 = self._area(sub(C, A), sub(D, A))                # triangle ACD
            pA, pB = p1 * (1 - a) + p3 * a, p1 * (1 - b) + p4 * b
            pC, pD = p2 * (1 - c) + p4 * c, p2 * (1 - d) + p3 * d
            St = S1 + S2
            pb2 = (S1 * (pA + pB + pC) + S2 * (pA + pC + pD)) / (3 * np.where(St > 0, St, 1.0))
            g2 = self.c2 * (3 * self.d21 + 6 * y - 3 * self.c2b * y**2)

            val = np.where(m1, g1 * pb1, 0) + np.where(m2, g2 * pb2, 0) + np.where(m3, g3 * pb3, 0)
            out[s:s + chunk] = np.einsum("t,etb->eb", self.w, val)
        return out if per_band else out.sum(axis=1)

    def integrated_pdos(self, E, weights, per_band=False, chunk=64):
        """N_p(E) = ∫^E g_p dE' exacta, sin grilla de energía (incluye tetraedros planos).
        Con weights ≡ 1 coincide con integrated_dos."""
        E = np.atleast_1d(np.asarray(E, float))
        p = np.take_along_axis(np.asarray(weights, float)[self.tetra], self.order, axis=1)
        p1, p2, p3, p4 = (p[:, i, :] for i in range(4))
        pmean = (p1 + p2 + p3 + p4) / 4
        e1, e2, e3, e4 = self.e1, self.e2, self.e3, self.e4
        out = np.zeros((len(E), self.nb))
        for s in range(0, len(E), chunk):
            x = E[s:s + chunk, None, None]
            m1 = (x >= e1) & (x < e2)
            m2 = (x >= e2) & (x < e3)
            m3 = (x >= e3) & (x < e4)

            # tramo 1: subtetraedro con vértice en 1 (fracción de volumen x2·x3·x4)
            x2, x3, x4 = (x - e1) * self.i21, (x - e1) * self.i31, (x - e1) * self.i41
            N1 = x2 * x3 * x4 * (p1 + (x2 * (p2 - p1) + x3 * (p3 - p1) + x4 * (p4 - p1)) / 4)

            # tramo 3: total menos el subtetraedro con vértice en 4
            y1, y2, y3 = (e4 - x) * self.i41, (e4 - x) * self.i42, (e4 - x) * self.i43
            N3 = pmean - y1 * y2 * y3 * (p4 + (y1 * (p1 - p4) + y2 * (p2 - p4) + y3 * (p3 - p4)) / 4)

            # tramo 2: tres subtetraedros (1,A,B,2), (2,A,B,C), (2,A,C,D), volúmenes ab, a(1-b)c, (1-a)cd
            a, b = (x - e1) * self.i31, (x - e1) * self.i41
            c, d = (x - e2) * self.i42, (x - e2) * self.i32
            pA, pB = p1 * (1 - a) + p3 * a, p1 * (1 - b) + p4 * b
            pC, pD = p2 * (1 - c) + p4 * c, p2 * (1 - d) + p3 * d
            N2 = (a * b * (p1 + pA + pB + p2)
                  + a * (1 - b) * c * (p2 + pA + pB + pC)
                  + (1 - a) * c * d * (p2 + pA + pC + pD)) / 4

            val = (np.where(m1, N1, 0) + np.where(m2, N2, 0) + np.where(m3, N3, 0)
                   + np.where(x >= e4, pmean, 0))
            out[s:s + chunk] = np.einsum("t,etb->eb", self.w, val)
        return out if per_band else out.sum(axis=1)

    def moments(self, weights):
        """(m0, m1) = (∫ g_p dE, ∫ E g_p dE), exactos bajo la interpolación lineal de ε y p.
        Usa <λiλj> = (1+δij)/20 en el tetraedro. m1/m0 es el centro de gravedad."""
        p = np.take_along_axis(np.asarray(weights, float)[self.tetra], self.order, axis=1)
        eps = np.stack([self.e1, self.e2, self.e3, self.e4], axis=1)
        m0 = np.einsum("t,tb->", self.w, p.sum(axis=1) / 4)
        m1 = np.einsum("t,tb->", self.w, ((eps * p).sum(axis=1) + eps.sum(axis=1) * p.sum(axis=1)) / 20)
        return m0, m1