import numpy as np 
from crystal import *
from hamiltonian import *
from dos import *
from fermi import *
from scipy.optimize import brentq
from analysis import *
import matplotlib.pyplot as plt

plt.rcParams["savefig.dpi"] = 300


def band_structure(H, a, g_up=None, g_dn=None, Egrid=None, E_F=0.0, save=None):

    factor = 2 * np.pi / a
    Gamma = np.array([0.0, 0.0, 0.0]) * factor
    H_pt  = np.array([0.0, 1.0, 0.0]) * factor
    N     = np.array([0.5, 0.5, 0.0]) * factor
    P     = np.array([0.5, 0.5, 0.5]) * factor

    path_nodes = [Gamma, H_pt, N, Gamma, P]
    k_points = 40
    k_path = []

    for i in range(len(path_nodes) - 1):
        segment = np.linspace(path_nodes[i], path_nodes[i+1], k_points, endpoint=(i == len(path_nodes) - 2))
        k_path.append(segment)

    k_path = np.vstack(k_path)

    energies_up, energies_dn = H.calculate_bands(k_path)

    energies_up = ry_to_eV(energies_up)
    energies_dn = ry_to_eV(energies_dn)

    if g_up is None:
        fast_band_plot(energies_up, energies_dn, k_path, k_points)
        print(f"Forma de las bandas up: {energies_up.shape}")
        return

    x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k_path, axis=0), axis=1))])
    ticks = x[[0, k_points - 1, 2 * k_points - 1, 3 * k_points - 1, -1]]
    ticks = x[np.r_[0, np.cumsum([k_points] * 3) - 1, len(x) - 1]]
    red, blue = "red", "blue"
    E = Egrid - E_F
    gmax = 1.05 * max(g_up.max(), g_dn.max())

    fig, (axL, axC, axR) = plt.subplots(1, 3, sharey=True, figsize=(7, 6), facecolor="white",
                                        gridspec_kw={"width_ratios": [1, 3, 1], "wspace": 0})

    axC.plot(x, energies_up - E_F, color=red, lw=1.4)
    axC.plot(x, energies_dn - E_F, color=blue, lw=1.4, ls="--")
    axC.set_xticks(ticks, ["Γ", "H", "N", "Γ", "P"])
    axC.set_xlim(x[0], x[-1])
    for t in ticks:
        axC.axvline(t, color="gray", lw=0.6)

    for ax, g, c in ((axL, g_up, red), (axR, g_dn, blue)):
        ax.plot(g, E, color=c, lw=1.4)
        ax.fill_betweenx(E, 0, g, where=E <= 0, color=c, alpha=0.25)
    axL.set_xlim(gmax, 0)
    axR.set_xlim(0, gmax)

    for ax in (axL, axC, axR):
        ax.axhline(0, color="black", lw=0.9, ls=":")

    axL.set_ylim(-9, 5)
    axL.set_ylabel(r"$E - E_F$ (eV)")
    axL.set_xlabel("DOS up (states/eV)")
    axR.set_xlabel("DOS down (states/eV)")
    for ax in (axL, axR): ax.set_xticks([t for t in ax.get_xticks() if 0 < t <= gmax])

    fig.tight_layout()

    plt.show()


def plot_dos(energies, g_up, g_dn, e_fermi=0.0):
    e_shifted = energies - e_fermi
    
    plt.figure(figsize=(8, 6))
    
    plt.plot(e_shifted, g_up, label='Spin Up', color='crimson', lw=2)
    plt.fill_between(e_shifted, 0, g_up, color='crimson', alpha=0.3)
    
    plt.plot(e_shifted, -g_dn, label='Spin Down', color='royalblue', lw=2)
    plt.fill_between(e_shifted, 0, -g_dn, color='royalblue', alpha=0.3)
    
    plt.axhline(0, color='black', lw=0.8, ls='--')
    plt.axvline(0, color='darkgreen', lw=1.5, ls=':', label='$E_F$')
    
    plt.xlabel(f'Energy - $E_F$ (eV)', fontsize=12)
    plt.ylabel('DoS (States/eV)', fontsize=12)
    #plt.title('Densidad de Estados (DoS) Resuelta por Espín', fontsize=14, fontweight='bold')
    
    y_ticks, _ = plt.yticks()
    plt.yticks(y_ticks, [str(abs(int(tick))) for tick in y_ticks])
    
    plt.xlim(min(e_shifted), max(e_shifted))
    plt.legend(loc='best', frameon=True)
    plt.grid(True, alpha=0.4, ls=':')
    plt.tight_layout()
    plt.show()

def plot_pdos(energies, g_up, g_dn, pdos_up, pdos_dn, e_fermi=0.0):
    e_shifted = energies - e_fermi
    
    plt.figure(figsize=(8, 6))

    # Dos
    plt.plot(e_shifted, g_up, color='black', lw=2)
    plt.plot(e_shifted, -g_dn, color='black', lw=2)
    
    pdos_colors = ['#4E79A7', '#F28E2B', '#59A14F', '#E15759', '#B07AA1']

    for i, orbital in enumerate(pdos_up.keys()):
        plt.plot(e_shifted, pdos_up[orbital], label=f'{orbital}', color=pdos_colors[i], lw=2)
        plt.fill_between(e_shifted, 0, pdos_up[orbital], alpha=0.3)
        
        plt.plot(e_shifted, -pdos_dn[orbital], color=pdos_colors[i], lw=2)
        plt.fill_between(e_shifted, 0, -pdos_dn[orbital], alpha=0.3)
    
    plt.axhline(0, color='black', lw=0.8, ls='--')
    plt.axvline(0, color='darkgreen', lw=1.5, ls=':', label='$E_F$')
    
    plt.xlabel(f'Energy - $E_F$ (eV)', fontsize=12)
    plt.ylabel('DoS (States/eV)', fontsize=12)
    #plt.title('Densidad de Estados (DoS) Resuelta por Espín', fontsize=14, fontweight='bold')
    
    y_ticks, _ = plt.yticks()
    plt.yticks(y_ticks, [str(abs(int(tick))) for tick in y_ticks])
    
    plt.xlim(min(e_shifted), max(e_shifted))
    plt.legend(loc='best', frameon=True)
    plt.grid(True, alpha=0.4, ls=':')
    plt.tight_layout()
    plt.show()


#####
a = 5.40570 # a.u.
a = au_to_angstrom(a)

NN = 3
structure = 'bcc'

data = ["data/SK_2-CP_Fe_bcc_up.json", # up data
            "data/SK_2-CP_Fe_bcc_dn.json"] # dn data

# ---- Create system
crystal = Crystal(structure=structure, a=a, NN = NN)
crystal.build_NN()

H = Hamiltonian(crystal.pos, spin = True)
H.load_param(data)
H.on_site()
H.first_NN()
H.second_NN()
H.third_NN()

# ---- Calculate band structures 
#band_structure(H, a)


# --- Calculate DoS
crystal.build_lattice()
crystal.load_irreducible_mesh("data/spts_bcc_v2.txt", "data/tetra_bcc.txt")

E_up, E_dn, C_up, C_dn = H.calculate_bands(crystal.k_irr_cart, return_vectors=True)
E_up, E_dn = ry_to_eV(E_up), ry_to_eV(E_dn)

dos_up = TetrahedronDOS(E_up, crystal.tetra, crystal.tetra_w)
dos_dn = TetrahedronDOS(E_dn, crystal.tetra, crystal.tetra_w)

# Energy delimitation for DoS calculation
Egrid = np.linspace(min(E_up.min(), E_dn.min()) - 0.5, max(E_up.max(), E_dn.max()) + 0.5, 1000)

# DoS integrated from -infinity to E (to calculate the Fermi energy)
N_tot = lambda E: dos_up.integrated_dos(E)[0] + dos_dn.integrated_dos(E)[0]
 
# Fe: [ar] 4s2 3d6, valence electrons = 8.0
valance_e = 8.0
E_F = brentq(lambda E: N_tot(E) - valance_e, Egrid[0], Egrid[-1])

g_up, g_dn = dos_up.dos(Egrid), dos_dn.dos(Egrid)
m = dos_up.integrated_dos(E_F)[0] - dos_dn.integrated_dos(E_F)[0]

print("m", m)
print("E_F", E_F)

# Plot DoS only
#plot_dos(Egrid, g_up, g_dn, E_F)

# ----- Calculate band structures & Plot DoS with band structure
band_structure(H, a, g_up, g_dn, Egrid, E_F)

# --- Calculate pDoS
GROUPS = {"s": [0], "p": [1, 2, 3], "t2g": [4, 5, 6], "eg": [7, 8]}

def group_weights(C):
    W = np.abs(C) ** 2
    return np.stack([W[:, idx, :].sum(axis=1) for idx in GROUPS.values()], axis=1)

# C_up or C_dn shape: (N_k, eigenvectors, N_bands) = (30, 9, 9)
Wg_up, Wg_dn = group_weights(C_up), group_weights(C_dn)

pdos_up = {name: dos_up.pdos(Egrid, Wg_up[:, i, :]) for i, name in enumerate(GROUPS)}
pdos_dn = {name: dos_dn.pdos(Egrid, Wg_dn[:, i, :]) for i, name in enumerate(GROUPS)}

plot_pdos(Egrid, g_up, g_dn,pdos_up, pdos_dn, E_F)

# --- Calculate Fermi surface 
crystal.build_BZ()                       # para b_vec y bz_faces
surf = fermi_surface(H, crystal, E_F)    # E_F en eV, del bisect de la DoS
print(sorted(surf))                      # qué bandas cruzan E_F, por espín

#plot_fermi_surface(surf, crystal, spin="up", bands=[4])   # una banda
'''plot_fermi_surface(surf, crystal, spin="up") 
plot_fermi_surface(surf, crystal, spin="dn")
plt.show()'''

# ---- Some analysis of the data we already have
# 1) momento y ocupación por grupo
occ = group_occupations(dos_up, dos_dn, Wg_up, Wg_dn, E_F)
print_occupations(occ)

# 2a) splitting por centros de gravedad
cen = exchange_splitting_centers(dos_up, dos_dn, Wg_up, Wg_dn, H)
print_centers(cen)
plot_pdos2(Egrid, pdos_up, pdos_dn, E_F, cen)
plt.show()
# 3) velocidad de Fermi
vel = fermi_velocities(H, surf)
velocity_summary(surf, vel)
plot_fermi_velocity(surf, vel, crystal, spin="up")
plot_fermi_velocity(surf, vel, crystal, spin="dn")
#plot_velocity_hist(surf, vel, spin="up")
#plot_velocity_hist(surf, vel, spin="dn")
plt.show()

# Obtain conductivity
sigma = conductivity_tensor(surf, vel)
for i in sigma:
    print(f"Spin {i[0]}, Band {i[1]+1}: Conductivity tensor (sigma/tau) =\n{sigma[i]}\n")
sigma_total_over_tau = sum(sigma.values())

sigma_xx_tot = np.trace(sigma_total_over_tau) / 3.0

sigma_spin = {}
for key, mat in sorted(sigma.items()):
    spin, banda = key
    s_xx = np.trace(mat) / 3.0
    aporte = (s_xx / sigma_xx_tot) * 100
    if spin not in sigma_spin: sigma_spin[spin] = 0.0
    sigma_spin[spin] += s_xx
    print(f"{spin:>6} {banda + 1:6d} {s_xx:20.3e} {aporte:11.2f}%")

print('-' * 48)
for spin, s_xx in sigma_spin.items():
  print(
      f"Subtotal {spin:>4}: {s_xx:16.3e} ({(s_xx / sigma_xx_tot) * 100:5.2f}%)"
  )

print(f"TOTAL sigma : {sigma_xx_tot:16.3e} (sigma·m·s)**-1")

# Polarización de espín de la conductividad (asumiendo llaves 'up'/'down' o similares)
espines = list(sigma_spin.keys())
s_up, s_dn = sigma_spin[espines[0]], sigma_spin[espines[1]]
P_sigma = (s_up - s_dn) / (s_up + s_dn)
print(f"Spin polarization = {P_sigma:+.4f} ({P_sigma * 100:+.2f}%)")
