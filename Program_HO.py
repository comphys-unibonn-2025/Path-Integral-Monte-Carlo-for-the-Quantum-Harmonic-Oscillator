import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

N = 1000      # number of time slices
a = 5       # time step taking into account hbar
mu2 = 0.01     # Constant of the quadratic term of potential
MCs = 500    # Monte Carlo steps (how many sets of paths do we update)

T = N*a      #Variable that accounts for the maximum time and is constant

a_values = [2.5, 5, 10, 50]

C = 0.25 #(=2*m/a**2) Define this variable C for better use of variables

for a in a_values:
    N = int(T/a)
    data1 = np.loadtxt(f"Eeff_a={a}_mu2={mu2}_C={C}_N={N}.txt")
    data0 = np.loadtxt(f"Eeff_a={a}_mu2={mu2}_C={C}_N={N}_E0.txt")

    E_eff = data1[0]

    E_min = np.min(E_eff)
    E_max = np.max(E_eff)

    margin = 0.05 * (E_max - E_min)

    counts, bin_edges = np.histogram(E_eff, bins=200, range=(E_min - margin, E_max + margin), density=True)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]

    def gaussian(x, mu, sigma):
        return (1/np.sqrt(2*np.pi*sigma**2)) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


    popt, pcov = curve_fit(gaussian, bin_centers, counts, p0=[np.mean(E_eff), np.std(E_eff)])

    mu_fit, sigma_fit = popt
    print(mu_fit+data0[0], np.sqrt(pcov[0,0])+data0[1]**2)

    x_plot = np.linspace(E_eff.min(), E_eff.max(), 400)
    plt.figure(figsize=(10, 6))
    plt.hist(E_eff, bins=200, range=(E_min - margin, E_max + margin), density=True, alpha=0.5, color='darkgreen', label='Distribution of energies')
    plt.plot(x_plot, gaussian(x_plot, mu_fit, sigma_fit), color='darkred', label='gaussian fit')
    plt.xlabel(r'$E_{\mathrm{eff}}$ $[\hbar \cdot s^{-1}]$', fontsize=18)
    plt.ylabel(r'Counts', fontsize=18)
    plt.rcParams.update({'font.size': 18})
    plt.legend(loc='upper right', fontsize=18)
    plt.grid()
    plt.savefig(f"Eeff_a={a}_mu2={mu2}_C={C}_N={N}_hist.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(10, 6))
    m = np.arange(N - 1)
    plt.errorbar(m, E_eff, yerr=data1[1], fmt='^', color='darkblue', capsize=5, label=r'Search for the plateau for best $E_{1}$')
    plt.xlabel(r'$m$', fontsize=18)
    plt.ylabel(r'Effective energy $E_{eff} \equiv E_{1}-E_{0}$', fontsize=18)
    plt.legend(fontsize=18)
    plt.grid()
    plt.savefig(f"Eeff_a={a}_mu2={mu2}_C={C}_N={N}.pdf", dpi=300, bbox_inches="tight")
    plt.show()