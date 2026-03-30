import numpy as np
from astropy.cosmology import Planck15 as cosmo


def flux(luminosity, redshift):
    """Returns the flux from a source with intrinsic `luminosity` at `redshift`."""
    d_luminosity = cosmo.luminosity_distance(redshift)
    return luminosity / (4 * np.pi * d_luminosity.value**2)


def observed_diff_num_flux_source_redshifts(lnE_s_bins, diff_num_luminosity, source_redshifts):
    """
    Returns the total observed neutrino flux given an intrinsic spectrum luminosity in log energy bins.

    Parameters
    ----------
    lnE_s_bins : 1D array-like, length nbins
        Source-frame energy bins, uniformly spaced in log.

    diff_num_luminosity : 1D array-like, length nbins-1
        Source-frame differential number luminosities (units counts per time per energy).
    
    source_redshifts : 1D array-like
        Redshift of each source.
    
    Returns
    -------
    lnE_obs_bins : 1D array-like, length nbins
        Observer-frame energy bins; same bin width as the input source-frame bins.

    total_diff_num_flux : 1D array-like, length nbins-1
        The total observed differential number flux in each observed energy bin.

    individual_obs_diff_num_flux : array-like, shape (nsources, nbins-1)
        The observed differential number flux of each individual source, in the observer frame.
    
    """
    # format and check our inputs
    lnE_s_bins = np.array(lnE_s_bins)
    diff_num_luminosity = np.array(diff_num_luminosity)
    source_redshifts = np.array(source_redshifts)
    assert len(diff_num_luminosity) == len(lnE_s_bins) - 1, "for N energy bins, there must be N-1 input differential number luminosities"

    # get the bin width from the source energy bins
    binwidth = np.diff(lnE_s_bins)[0]
    # !! BUG: assumes that the source-frame energy bins are uniformly spaced.
    # I should check this explicitly and throw an error if not the case

    # what are the bin shifts associated with each source?
    binshifts = np.array([
        np.log10(1 + z) for z in source_redshifts
    ])

    # construct the observed grid based on these bin shifts
    lnE_obs_bins = np.arange(lnE_s_bins.min() - binshifts.max(), lnE_s_bins.max() - binshifts.min(), binwidth)

    # and get the bin centers
    lnE_s_centers = (lnE_s_bins[1:] + lnE_s_bins[:-1]) / 2
    lnE_obs_centers = (lnE_obs_bins[1:] + lnE_obs_bins[:-1]) / 2
    # number of bins
    nbins = len(lnE_obs_centers)

    individual_diff_num_flux = np.zeros((len(source_redshifts), nbins))
    total_diff_num_flux = np.zeros_like(lnE_obs_centers)
    # indices of the observed energy grid
    for i, z in enumerate(source_redshifts):
        observed_diff_num_flux_s = (1+z) * flux(diff_num_luminosity, z) # we pick up a (1+z) factor from the log binning ! **but check this
        lnE_obs = lnE_s_centers - binshifts[i]
        # map these observed energies to the correct indices on the common grid
        idx = np.rint((lnE_obs - lnE_obs_centers.min()) / binwidth).astype(int)
        # keep only indices that land inside the global grid
        m = (idx >= 0) & (idx < nbins)
        individual_diff_num_flux[i][idx[m]] = observed_diff_num_flux_s[m]
        total_diff_num_flux[idx[m]] += observed_diff_num_flux_s[m]
    
    return lnE_obs_bins, total_diff_num_flux, individual_diff_num_flux


def observed_diff_num_flux(lnE_s_bin_edges, diff_num_luminosity, zbin_edges, sources_per_bin):
    """
    Returns the total observed neutrino flux given an intrinsic spectrum luminosity in log energy bins,
    redshift bin edges, and the number of sources in each redshift bin.

    Parameters
    ----------
    lnE_s_bin_edges : 1D array-like, length nbins+1
        Source-frame energy bin edges, uniformly spaced in log.

    diff_num_luminosity : 1D array-like, length nbins-1
        Source-frame differential number luminosities (units counts per time per energy).

    zbin_edges : 1D array-like, length nzbins+1
        Redshift bin edges.

    sources_per_bin : 1D array-like, length nzbins
        Number of sources in each redshift bin.
    
    Returns
    -------
    lnE_obs_bin_edges : 1D array-like, length nbins+1
        Observer-frame energy bin edges; same bin width as the input source-frame bins.
    
    lnE_obs_bins : 1D array-like, length nbins
        Observer-frame energy bin centers.

    total_diff_num_flux : 1D array-like, length nbins
        The total observed differential number flux in each observed energy bin.

    obs_diff_num_flux_per_z : array-like, shape (nzbins, nbins)
        The observed differential number flux of a single source at each redshift, in the observer frame.
    
    """
    # format and check our inputs
    lnE_s_bin_edges = np.array(lnE_s_bin_edges)
    diff_num_luminosity = np.array(diff_num_luminosity)
    zbin_edges = np.array(zbin_edges)
    sources_per_bin = np.array(sources_per_bin)
    assert len(diff_num_luminosity) == len(lnE_s_bin_edges) - 1, "length of input luminosity array must match the number of energy bins"
    assert len(sources_per_bin) == len(zbin_edges) - 1, "length of sources_per_bin must match the number of redshift bins"

    # get the bin width from the source energy bins
    binwidth = np.diff(lnE_s_bin_edges)[0]
    # !! BUG: assumes that the source-frame energy bins are uniformly spaced.
    # I should check this explicitly and throw an error if not the case

    # get the bin centers
    lnE_s_bins = (lnE_s_bin_edges[1:] + lnE_s_bin_edges[:-1]) / 2
    zbins = (zbin_edges[1:] + zbin_edges[:-1]) / 2

    # what are the bin shifts associated with each redshift?
    zbinshifts = np.array([
        np.log10(1 + z) for z in zbins
    ])

    # construct the observed energy grid based on these bin shifts
    lnE_obs_bin_edges = np.arange(lnE_s_bin_edges.min() - zbinshifts.max(),
                             lnE_s_bin_edges.max() - zbinshifts.min(), binwidth)
    lnE_obs_bins = (lnE_obs_bin_edges[1:] + lnE_obs_bin_edges[:-1]) / 2
    nbins = len(lnE_obs_bins)

    # what are the bin shifts associated with each source?
    binshifts = np.array([
        np.log10(1 + z) for z in zbin_edges
    ])

    obs_diff_num_flux_per_z = np.zeros((len(zbins), len(lnE_obs_bins)))
    total_diff_num_flux = np.zeros_like(lnE_obs_bins)
    for i, z in enumerate(zbins):
        # the observed differential number flux from a single source at this redshift
        observed_diff_num_flux_s = (1 + z) * flux(diff_num_luminosity, z)
            # _s indicates that this is still in the source-energy frame
            # and this is for a single source at this redshift!
        # at what energies are these fluxes observed?
        lnE_obs = lnE_s_bins - binshifts[i]
        # map these observed energies to the correct indices on the common grid
        idx = np.rint((lnE_obs - lnE_obs_bins.min()) / binwidth).astype(int)
        # keep only indices that land inside the global grid
        m = (idx >= 0) & (idx < nbins)
        obs_diff_num_flux_per_z[i][idx[m]] = observed_diff_num_flux_s[m]
        total_diff_num_flux[idx[m]] += (observed_diff_num_flux_s[m] * sources_per_bin[i])
            # multiply the observed flux from a single source at this redshift by
            #   the number of sources in this redshift bin
    
    return {
        'lnE_obs_bin_edges' : lnE_obs_bin_edges,
        'lnE_obs_bins' : lnE_obs_bins,
        'total_diff_num_flux' : total_diff_num_flux,
        'obs_diff_num_flux_per_z' : obs_diff_num_flux_per_z
    }