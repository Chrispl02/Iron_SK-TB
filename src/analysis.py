import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import simpson
from scipy.optimize import linear_sum_assignment
from hamiltonian import ry_to_eV

# Índices de ORBITAL: s=0; x,y,z=1..3; xy,yz,zx=4..6 (t2g); x2-y2, 3z2-r2=7,8 (eg)
GROUPS = {"s": [0], "p": [1, 2, 3], "t2g": [4, 5, 6], "eg": [7, 8]}
EVA_TO_1E5_MS = 1.5193          # 1 eV·Å / ħ = 1.5193e5 m/s


def group_weights(C):
    """(Nk, 9, 9) autovectores -> (Nk, 4, banda): suma de |C|² sobre los orbitales de cada grupo."""
    W = np.abs(C) ** 2
    return np.stack([W[:, idx, :].sum(axis=1) for idx in GROUPS.values()], axis=1)


# ======================================================================
# 1) MOMENTO Y OCUPACIÓN POR GRUPO
# ======================================================================
def group_occupations(dos_up, dos_dn, Wg_up, Wg_dn, E_F):
    """n_g^σ = N_p(E_F) exacta; m_g = n↑ − n↓ (μ_B)."""
    res = {}
    for i, name in enumerate(GROUPS):
        n_up = dos_up.integrated_pdos(E_F, Wg_up[:, i, :])[0]
        n_dn = dos_dn.integrated_pdos(E_F, Wg_dn[:, i, :])[0]
        res[name] = dict(n_up=n_up, n_dn=n_dn, n=n_up + n_dn, m=n_up - n_dn)
    N_up, N_dn = dos_up.integrated_dos(E_F)[0], dos_dn.integrated_dos(E_F)[0]
    res["total"] = dict(n_up=N_up, n_dn=N_dn, n=N_up + N_dn, m=N_up - N_dn)
    res["check"] = dict(n_up=sum(res[g]["n_up"] for g in GROUPS) - N_up,
                        n_dn=sum(res[g]["n_dn"] for g in GROUPS) - N_dn)
    return res


def print_occupations(res):
    print(f"{'grupo':>6} {'n_up':>8} {'n_dn':>8} {'n':>8} {'m (μB)':>9}")
    for name in list(GROUPS) + ["total"]:
        r = res[name]
        print(f"{name:>6} {r['n_up']:8.4f} {r['n_dn']:8.4f} {r['n']:8.4f} {r['m']:+9.4f}")
    print(f"chequeo Σgrupos − total: up {res['check']['n_up']:+.1e}, dn {res['check']['n_dn']:+.1e}")


# ======================================================================
# 2) SPLITTING DE INTERCAMBIO
# ======================================================================
def exchange_splitting_centers(dos_up, dos_dn, Wg_up, Wg_dn, H=None):
    """Calculates the spllitting of the centers of gravity of the projected DoS for each group."""
    out = {}
    for i, name in enumerate(GROUPS):
        m0u, m1u = dos_up.moments(Wg_up[:, i, :])
        m0d, m1d = dos_dn.moments(Wg_dn[:, i, :])
        Cu, Cd = m1u / m0u, m1d / m0d
        out[name] = dict(C_up=Cu, C_dn=Cd, delta=Cd - Cu)
        if H is not None:
            idx = GROUPS[name]
            eu = ry_to_eV(np.mean(np.diag(H.H_on_site[0])[idx]))
            ed = ry_to_eV(np.mean(np.diag(H.H_on_site[1])[idx]))
            out[name]["delta_onsite"] = ed - eu
    return out


def print_centers(cen):
    print(f"{'grupo':>6} {'C_up':>9} {'C_dn':>9} {'Δ=C↓−C↑':>10} {'Δ on-site':>10}")
    for name, r in cen.items():
        print(f"{name:>6} {r['C_up']:9.4f} {r['C_dn']:9.4f} {r['delta']:10.4f} "
              f"{r.get('delta_onsite', float('nan')):10.4f}")


def plot_pdos2(E, pdos_up, pdos_dn, E_F, centers=None):
    """PDoS per group, one subplot per group. If centers is given, vertical lines are drawn."""
    fig, axes = plt.subplots(len(GROUPS), 1, sharex=True, figsize=(7, 8))
    for ax, name in zip(axes, GROUPS):
        ax.fill_between(E, pdos_up[name], color="tab:blue", alpha=0.5)
        ax.fill_between(E, -pdos_dn[name], color="tab:red", alpha=0.5)
        ax.axvline(E_F, color="k", ls="--", lw=0.8)
        if centers is not None:
            ax.axvline(centers[name]["C_up"], color="tab:blue", lw=1)
            ax.axvline(centers[name]["C_dn"], color="tab:red", lw=1)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_ylabel(f"PDoS {name}")
    axes[-1].set_xlabel("E (eV)")
    fig.tight_layout()
    return fig


# ======================================================================
# 3) VELOCIDAD DE FERMI
# ======================================================================
def fermi_velocity(H, K, spin, band, chunk=20000):
    d = H.H_R_up if spin == 0 else H.H_R_dn
    R = np.array(list(d.keys()))                                   # (M, 3) en Å
    HR = np.array(list(d.values())).reshape(len(R), -1)            # (M, 81)
    out = np.empty((len(K), 3))
    for s in range(0, len(K), chunk):
        k = K[s:s + chunk]
        ph = np.exp(1j * k @ R.T)                                  # (n, M)
        Hk = H.H_on_site[spin] + (ph @ HR).reshape(-1, 9, 9)
        _, V = np.linalg.eigh(Hk)
        c = V[:, :, band]                                          # (n, 9) autovector de la banda
        rho = (c.conj()[:, :, None] * c[:, None, :]).reshape(len(k), 81)
        q = rho @ HR.T                                             # (n, M) = <c|H_R|c>
        out[s:s + chunk] = np.real((1j * ph * q) @ R)              # Ry·Å
    return ry_to_eV(out)


def fermi_velocities(H, surfaces):
    """Input to calculate fermi velocity"""
    return {key: fermi_velocity(H, v, 0 if key[0] == "up" else 1, key[1])
            for key, (v, f) in surfaces.items() if len(f) > 0}


def _face_speed_and_area(v, f, vel):
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    speed = np.linalg.norm(vel, axis=1)[f].mean(axis=1)            # |ħv| promedio por cara
    return speed, area


def velocity_summary(surfaces, vel):
    # Just to print
    print(f"{'spin':>4} {'banda':>5} {'área':>8} {'<ħ|v|>':>8} {'mín':>7} {'máx':>7} {'<|v|> 1e5 m/s':>14}")
    rows = {}
    for key in vel:
        v, f = surfaces[key]
        speed, area = _face_speed_and_area(v, f, vel[key])
        mean = (area * speed).sum() / area.sum()
        rows[key] = dict(area=area.sum(), mean=mean, min=speed.min(), max=speed.max())
        print(f"{key[0]:>4} {key[1] + 1:5d} {area.sum():8.3f} {mean:8.3f} {speed.min():7.3f} "
              f"{speed.max():7.3f} {mean * EVA_TO_1E5_MS:14.2f}")
    return rows


def plot_fermi_velocity(surfaces, vel, crystal, spin="up", bands=None, cmap="viridis", ncols=3):

    keys = [k for k in vel if k[0] == spin and (bands is None or k[1] in bands)]
    speeds = {k: np.linalg.norm(vel[k], axis=1) for k in keys}
    norm = Normalize(min(s.min() for s in speeds.values()), max(s.max() for s in speeds.values()))
    cm = plt.get_cmap(cmap)
    ncols = min(ncols, len(keys)); nrows = int(np.ceil(len(keys) / ncols))
    fig = plt.figure(figsize=(4.5 * ncols, 4.5 * nrows))
    lim = np.abs(crystal.bz_vertices).max() * 1.05
    for i, key in enumerate(keys):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        v, f = surfaces[key]
        ax.add_collection3d(Poly3DCollection(crystal.bz_faces, facecolors=(0, 0, 0, 0),
                                             edgecolors="gray", linewidths=0.5))
        c = speeds[key][f].mean(axis=1)
        ax.add_collection3d(Poly3DCollection(v[f], facecolors=cm(norm(c)), edgecolors="none"))
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim),
               xlabel="kx", ylabel="ky", zlabel="kz", title=f"Banda {key[1] + 1}, spin {spin}")
        ax.set_box_aspect([1, 1, 1])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=fig.axes, shrink=0.6, label="ħ|v$_F$| (eV·Å)")
    return fig


def plot_velocity_hist(surfaces, vel, spin="up", bands=None, nbins=40):
    
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in vel:
        if key[0] != spin or (bands is not None and key[1] not in bands):
            continue
        v, f = surfaces[key]
        speed, area = _face_speed_and_area(v, f, vel[key])
        ax.hist(speed, bins=nbins, weights=area / area.sum(), histtype="step", lw=1.5,
                label=f"Banda {key[1] + 1}")
    ax.set_xlabel("ħ|v$_F$| (eV·Å)")
    ax.legend(); fig.tight_layout()
    return fig