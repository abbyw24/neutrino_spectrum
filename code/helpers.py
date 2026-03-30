"""
Helper functions for computing neutrino flux: intrinsic spectra and cosmologies.
"""
import numpy as np
import astropy.constants as const
import astropy.units as u
from astropy.cosmology import Planck15 as cosmo


"""
SPECTRAL SHAPES
"""
def gaussian(x, mu, sigma):
    return 1. / (np.sqrt(2. * np.pi) * sigma) * np.exp(-((x - mu) / sigma)**2 / 2)

def power_law_logbins(x, power, amplitude=1.):
    """
    Returns a power law given x values in (natural) log space, the power, and optional overall
    amplitude (default is 1).
    """
    return amplitude * np.exp(power * x)

def power_law_cutoff_logbins(x, power, cutoff, amplitude=1.):
    """
    Returns a power law with a cutoff given x values in (natural) log space, the power, the
    location of the cutoff, and optional amplitude at the cutoff (default is 1.)
    """
    P_powerlaw = amplitude * np.exp(power * (x - cutoff))
    P_cutoff = np.zeros_like(x)
    mask = (x > cutoff)
    P_cutoff[mask] = P_powerlaw[mask]
    return P_cutoff

def broken_power_law_logbins(x, xbreak, power1, power2, amplitude=1.):

    # get an empty array, and mask before and after the break
    P = np.empty_like(x)
    mask = (x < xbreak)

    # ensure continuity at the break
    P[mask] = amplitude * np.exp(power1 * (x[mask] - xbreak))
    P[~mask] = amplitude * np.exp(power2 * (x[~mask] - xbreak))

    return P


"""
COSMOLOGY
"""
# this function is defined such that the Hubble rate is H(z) = H_0 E(z)
def E(z):
    """E(z) as defined in Peebles (1993) given a flat universe (\Omega_k = 0)."""
    return np.sqrt(cosmo.Om0 * (1 + z)**3 + cosmo.Ode0)

# now define the differential comoving volume
def dVcdOmegadz(z):
    d_H = const.c / cosmo.H(0)  # Hubble distance
    d_C = cosmo.comoving_distance(z)  # in a flat Universe, the angular diameter distance is the comoving distance divided by (1 + z)
    return (d_H * d_C**2 / E(z)).to(u.Mpc**3)

"""
MISC
"""
def bin_centers(bin_edges):
    return 0.5 * (bin_edges[1:] + bin_edges[:-1])

def Esqflux(lnE, flux):
    return np.exp(lnE)**2 * flux