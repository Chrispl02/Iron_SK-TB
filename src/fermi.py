import itertools
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
from hamiltonian import ry_to_eV
from matplotlib.patches import Patch

def fermi_surface(H, crystal, E_F, N=61, pad=1.05):
    """E_F in eV. Gives {(spin, band): (vertices, faces)} cutted to BZ."""
    lim = pad * np.abs(crystal.bz_vertices).max()
    ax = np.linspace(-lim, lim, N)
    dk = ax[1] - ax[0]
    K = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    E = [ry_to_eV(e) for e in H.eigvals_batch(K)]

    # k·G <= |G|**2/2 for G short define the Wigner-Seitz zone
    idx = [i for i in itertools.product((-1, 0, 1), repeat=3) if any(i)]
    G = np.array(idx) @ crystal.b_vec

    surfaces = {}
    for spin, Es in zip(("up", "dn"), E):
        Es = Es.reshape(N, N, N, -1)
        for n in range(Es.shape[-1]):
            band = Es[..., n]
            if not (band.min() < E_F < band.max()):
                continue                                   # this band does not cross E_F
            v, f, _, _ = marching_cubes(band, level=E_F, spacing=(dk, dk, dk))
            v = v - lim
            cen = v[f].mean(axis=1)
            keep = (cen @ G.T <= 0.5 * (G**2).sum(axis=1) + 1e-9).all(axis=1)
            surfaces[(spin, n)] = (v, f[keep])
    return surfaces


def plot_fermi_surface(surfaces, crystal, spin="up", bands=None, ax=None):
    if ax is None:
        ax = plt.figure(figsize=(7, 7)).add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(crystal.bz_faces, facecolors=(0, 0, 0, 0),
                                         edgecolors="gray", linewidths=0.6))
    cmap = plt.get_cmap("tab10")
    handles = []
    for (s, n), (v, f) in surfaces.items():
        if s != spin or (bands is not None and n not in bands) or len(f) == 0:
            continue
        color = cmap(n % 10)
        ax.add_collection3d(Poly3DCollection(v[f], facecolors=color, alpha=0.6,
                                             edgecolors="none"))
        handles.append(Patch(facecolor=color, alpha=0.6, label=f"Banda {n + 1}"))
    lim = np.abs(crystal.bz_vertices).max() * 1.05
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim),
           xlabel="kx (1/A)", ylabel="ky (1/A)", zlabel="kz (1/A)",
           title=f"Superficie de Fermi, spin {spin}")
    ax.set_box_aspect([1, 1, 1])
    ax.legend(handles=handles, loc="upper left")
    return ax
