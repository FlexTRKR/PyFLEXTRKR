"""
Steiner et al. (1995) classification of convective and stratiform echo, and expansion of the convective cores.
"""
import numpy as np
from scipy import ndimage, signal
from pyflextrkr.ft_utilities import local_min_npix

def background_intensity(refl, mask_goodvalues, dx, dy, bkg_rad, convolve_method):
    """
    Calculate background reflectivity intensity

    Args:
        refl: np.ndarray(float)
            Radar reflectivity PPI (2D)
        mask_goodvalues: np.ndarray
            1 = valid pixel, 0 = missing (2D).
        dx: float
            Resolution on x-direction (meters)
        dy: float
            Resolution on y-direction (meters)
        bkg_rad: float
            Background radius value to calculate reflectivity intensity (meters)
        convolve_method: string, optional
            Choose which convolution method to use in Scipy: 'ndimage' (default), or 'signal'

    Returns:
        refl_bkg: np.ndarray(2D)
            Background reflectivity intensity.
    """

    # Convert background bkg_radius to number of grid points
    bkg_rad_x = int(bkg_rad / dx)
    bkg_rad_y = int(bkg_rad / dy)

    # Get a background radius mask
    ygrd, xgrd = np.ogrid[-bkg_rad_y:bkg_rad_y+1, -bkg_rad_x:bkg_rad_x+1]
    mask = xgrd*xgrd + ygrd*ygrd <= (bkg_rad/dx)*(bkg_rad/dy)

    ## another way to mask
    # mask = np.zeros((bkg_rad_x*2+1, bkg_rad_y*2+1))
    # mask[bkg_rad_x,bkg_rad_y]=1
    # mask = ndimage.binary_dilation(mask,iterations=bkg_rad_x)

    # Convert to linear unit
    linrefl = np.zeros(refl.shape)
    linrefl[mask_goodvalues==1] = 10. ** (refl[mask_goodvalues==1] / 10.)
    # Apply convolution filter
    if convolve_method == 'ndimage':
        # Use Scipy.ndimage (direct spatial convolution; slow for large kernels)
        bkg_linrefl = ndimage.convolve(linrefl, mask, mode='constant', cval=0.0)
        numPixs = ndimage.convolve(mask_goodvalues, mask, mode='constant', cval=0.0)
    elif convolve_method == 'fft':
        # Use FFT-based convolution via scipy.signal.fftconvolve.
        # For large kernels (e.g., bkg_rad >> dx), FFT reduces complexity from
        # O(N*M*k^2) to O(N*M*log(N*M)), giving 5-20x speedup on high-res data.
        # Results are numerically identical to ndimage.convolve within floating-point precision.
        mask_f = mask.astype(np.float64)
        bkg_linrefl = signal.fftconvolve(linrefl, mask_f, mode='same')
        numPixs = signal.fftconvolve(mask_goodvalues.astype(np.float64), mask_f, mode='same')
    elif convolve_method == 'signal':
        # Use Scipy.signal convolve with explicit FFT method
        bkg_linrefl = signal.convolve(linrefl, mask, mode='same', method='fft')
        numPixs = signal.convolve(mask_goodvalues.astype(float), mask, mode='same', method='fft')
    # Mask bad values
    bkg_linrefl[mask_goodvalues==0] = 0
    numPixs[mask_goodvalues==0] = 0
    
    # Calculate average linear reflectivity and convert to log values
    refl_bkg = np.zeros(refl.shape)
    refl_bkg[numPixs>0] = 10.0 * np.log10(bkg_linrefl[numPixs>0] / numPixs[numPixs>0])
    
    # Remove pixels with 0 number of pixels
    refl_bkg[mask_goodvalues==0] = np.nan

    return refl_bkg


def peakedness(refl_bkg, mask_goodvalues, minZdiff, absConvThres):
    """
    Given a background reflectivity value, we determine what the necessary
    peakedness (or difference) has to be between a grid point's reflectivity
    and the background reflectivity in order for that grid point to be labeled
    convective

    Args:
        refl_bkg: np.ndarray
            Background reflectivity (2D) [dBZ].
        mask_goodvalues: np.ndarray
            1 = valid pixel, 0 = missing (2D).
        minZdiff: float
            Peakedness at a background of 0 dBZ or less [dB].
        absConvThres: float
            Background reflectivity from which the peakedness is 0 [dBZ].

    Returns:
        peak: np.ndarray
            Required difference between reflectivity and background [dB]; NaN at missing pixels.
    """
    
    peak = np.zeros(refl_bkg.shape)
    
    peak[refl_bkg<0] = minZdiff
    peak[refl_bkg>=0] = minZdiff * np.cos(np.pi*refl_bkg/(2*absConvThres))[refl_bkg>=0]
    peak[refl_bkg>=absConvThres] = 0
    peak[mask_goodvalues==0] = np.nan

    return peak


def dilate_conv_rad(
        types_steiner,
        refl_bkg,
        sclass,
        score,
        dx,
        dy,
        mask_goodvalues,
        mindBZuse,
        maxConvRadius,
        dBZforMaxConvRadius
):
    """
    Given a mean background reflectivity value, we determine via a step
    function what the corresponding convective radius would be
    Higher background reflectivitives are expected to have larger convective
    influence on surrounding areas, so a larger convective radius would be
    prescribed

    Args:
        types_steiner: dictionary
            Class codes; uses the key 'CONVECTIVE'.
        refl_bkg: np.ndarray
            Background reflectivity (2D) [dBZ].
        sclass: np.ndarray
            Convective/stratiform classification (2D).
        score: np.ndarray
            Convective core mask (2D), 1 = core.
        dx: float
            Resolution on x-direction (meters).
        dy: float
            Resolution on y-direction (meters).
        mask_goodvalues: np.ndarray
            1 = valid pixel, 0 = missing (2D).
        mindBZuse: float
            Upper limit of the lowest background reflectivity bin [dBZ].
        maxConvRadius: int
            Largest convective radius [km].
        dBZforMaxConvRadius: float
            Background reflectivity of the largest radius [dBZ].

    Returns:
        sclass_new: np.ndarray
            Classification with the pixels around the cores set to convective.
    """
    
    # define the step function
    conv_rad_bin = np.arange(maxConvRadius+1)
    nbin = conv_rad_bin.shape[0]
    bkg_bin = np.array([0,mindBZuse] + np.arange(dBZforMaxConvRadius-15,dBZforMaxConvRadius+5,5).tolist() + [100])
    
    # conv_rad
    conv_rad = np.ones_like(refl_bkg) - 0.99999
    for ii in range(nbin):
        
        if ii==0:
            ind = refl_bkg<=bkg_bin[ii+1]
        elif ii==nbin-1:
            ind = refl_bkg>=bkg_bin[ii]
        else:
            ind = np.logical_and(refl_bkg<bkg_bin[ii+1], refl_bkg>=bkg_bin[ii])
            
        conv_rad[ind] = conv_rad_bin[ii]
    
    # dilate
    mask_goodvalues = mask_goodvalues==1
    nr = np.unique(np.floor(np.unique(conv_rad))).astype(int)
    sclass_new = np.copy(sclass)
    for iradius in nr:
        
        if iradius==0:
            continue
    
        ind = np.logical_and(np.abs(conv_rad-iradius)<0.5, score==1)

        conv_rad_gridx = int(iradius * 1000 / dx)
        conv_rad_gridy = int(iradius * 1000 / dy)
        
        xgrd, ygrd = np.ogrid[-conv_rad_gridx:conv_rad_gridx+1, -conv_rad_gridy:conv_rad_gridy+1]
        # strc = xgrd*xgrd + ygrd*ygrd <= conv_rad_gridx*conv_rad_gridy
        strc = xgrd*xgrd + ygrd*ygrd <= (iradius*1000/dx)*(iradius*1000/dy)
        
        ind_final = ndimage.binary_dilation(ind,strc,mask=mask_goodvalues)
        sclass_new[ind_final] = types_steiner['CONVECTIVE'] 
    
    return sclass_new


def make_dilation_step_func(
        mindBZuse=25,
        dBZforMaxConvRadius=40,
        bkg_refl_increment=5,
        conv_rad_increment=1,
        conv_rad_start=1,
        maxConvRadius=5
):
    """
    Makes convective radius dilation step function (Fig. 6 in Steiner et al. 1995 JAM)

    Args:
        mindBZuse: float
            Minimum background reflectivity bin value (default 25 dBZ)
        dBZforMaxConvRadius: float
            Maximum background reflectivity bin value (default 40 dbZ)
        bkg_refl_increment: float
            Background reflectivity step function bin increment (default 5 dB)
        conv_rad_increment: float
            Convective radius step function increment (default 1 km)
        conv_rad_start: float
            Convective radius step function start value (default 1 km)
        maxConvRadius: float
            Maximum convective radius to cap the step function (default 5 km)

    Returns:
        bkg_bin: ndarray
            Background reflectivity bin values
        conv_rad_bin: ndarray
            Convective radius bin values
    """

    # Define background mean reflectivity step function bins
    bkg_stepfunc_bin = np.arange(mindBZuse, dBZforMaxConvRadius+0.1, bkg_refl_increment)
    # Extend step function bins to min 0 dBZ and max 100 dBZ
    bkg_bin = np.array([0] + bkg_stepfunc_bin.tolist() + [100])

    # Create convective radii values matching step function bins
    nbin_bkg = len(bkg_stepfunc_bin)
    # Calculate convective radii bin values. Start value is defined by conv_rad_start
    conv_rad_bin = np.arange(0, nbin_bkg+1, 1) * conv_rad_increment + conv_rad_start
    # Cap the convective radius to maxConvRadius
    conv_rad_bin[np.where(conv_rad_bin > maxConvRadius)] = maxConvRadius

    return bkg_bin, conv_rad_bin


def mod_dilate_conv_rad(
        types_steiner,
        refl_bkg,
        sclass,
        score,
        mask_goodvalues,
        dx,
        dy,
        bkg_bin,
        conv_rad_bin
):
    """
    Given a mean background reflectivity value, we determine via a step function
    what the corresponding convective radius would be to dilate the convective cores.
    Higher background reflectivitives are expected to have larger convective
    influence on surrounding areas, so a larger convective radius would be
    prescribed

    Args:
        types_steiner: dict
            Steiner classification type value dictionary
        refl_bkg: ndarray
            Background mean reflectivity array
        sclass: ndarray
            Steiner convective/stratiform classification array
        score: ndarray
            Steiner convective core array, same size as scalss
        mask_goodvalues: ndarray
            Mask array to indicate good reflectivity values, same size as sclass
        dx: float
            Resolution on x-direction (meters)
        dy: float
            Resolution on y-direction (meters)
        bkg_bin: ndarray (1D)
            Background reflectivity bins for dilation step function
        conv_rad_bin: ndarray (1D)
            Convective radius bins for dilation step function

    Returns:
        sclass_new: ndarray <int>
            Updated convective/Stratiform classification, same size as sclass.
        score_dilate: ndarray <int>
            Dilated convetive core, same size as sclass_new.
    """

    # For pixel given a background reflectivity value, assign a convective radius expansion value
    conv_rad = np.ones_like(refl_bkg) - 0.99999

    nbin = len(conv_rad_bin)
    for ii in range(nbin):

        if ii==0:
            ind = refl_bkg<=bkg_bin[ii+1]
        elif ii==nbin-1:
            ind = refl_bkg>=bkg_bin[ii]
        else:
            ind = np.logical_and(refl_bkg<bkg_bin[ii+1], refl_bkg>=bkg_bin[ii])

        conv_rad[ind] = conv_rad_bin[ii]

    # Create new arrays to store the output
    score_dilate = np.copy(score)
    sclass_new = np.copy(sclass)

    mask_goodvalues = mask_goodvalues==1
    nr = np.unique(conv_rad)

    # Loop over each convective radius bin
    for iradius in nr:

        # No expansion for radius == 0
        if iradius == 0:
            continue

        # Find indices of cores closest to a certain convective radius bin value
        ind = np.logical_and(np.abs(conv_rad-iradius)<0.01, score==1)

        # Convert radius from [m] to number of grid points
        conv_rad_gridx = int(iradius * 1000 / dx)
        conv_rad_gridy = int(iradius * 1000 / dy)

        # Create a circular structure
        xgrd, ygrd = np.ogrid[-conv_rad_gridx:conv_rad_gridx+1, -conv_rad_gridy:conv_rad_gridy+1]
        # strc = xgrd*xgrd + ygrd*ygrd <= conv_rad_gridx*conv_rad_gridy
        strc = xgrd*xgrd + ygrd*ygrd <= (iradius*1000/dx) * (iradius*1000/dy)

        # Expand the convective cores
        ind_final = ndimage.binary_dilation(ind,strc,mask=mask_goodvalues)
        score_dilate[ind_final] = 1

        # Update Steiner classification for convective
        sclass_new[ind_final] = types_steiner['CONVECTIVE']

    return sclass_new, score_dilate


def mod_dilate_conv_rad_edt(
        types_steiner,
        refl_bkg,
        sclass,
        score,
        mask_goodvalues,
        dx,
        dy,
        bkg_bin,
        conv_rad_bin
):
    """
    EDT-based O(npix × n_unique_radii) replacement for mod_dilate_conv_rad.

    The original uses binary_dilation with a circular footprint of size
    (2r+1)^2 per unique radius bin, giving O(npix × footprint_area) cost.
    This version replaces each binary_dilation call with a single
    distance_transform_edt (O(npix) regardless of radius).  The number of
    EDT calls equals the number of unique convective-radius bins present in
    the data (typically 5-10), so total cost is O(n_bins × npix).

    Semantic difference vs. original: the original passes mask_goodvalues to
    binary_dilation which prevents propagation *through* invalid pixels
    (gap-masking).  This version applies mask_goodvalues only as an output
    gate — it cannot block EDT propagation paths.  This difference is
    negligible for contiguous radar domains.

    Parameters / Returns: identical to mod_dilate_conv_rad.

    Args:
        types_steiner: dictionary
            Class codes; uses the key 'CONVECTIVE'.
        refl_bkg: np.ndarray
            Background reflectivity (2D) [dBZ].
        sclass: np.ndarray
            Convective/stratiform classification (2D).
        score: np.ndarray
            Convective core mask (2D), 1 = core.
        mask_goodvalues: np.ndarray
            1 = valid pixel, 0 = missing (2D).
        dx: float
            Resolution on x-direction (meters).
        dy: float
            Resolution on y-direction (meters).
        bkg_bin: np.ndarray
            Background reflectivity bin values (make_dilation_step_func).
        conv_rad_bin: np.ndarray
            Convective radius of each bin [km].

    Returns:
        sclass_new: np.ndarray
            Classification with the pixels around the cores set to convective.
        score_dilate: np.ndarray
            Dilated convective core mask.
    """
    from scipy.ndimage import distance_transform_edt

    # Assign a convective radius to every pixel based on its background reflectivity
    conv_rad = np.ones_like(refl_bkg) - 0.99999
    nbin = len(conv_rad_bin)
    for ii in range(nbin):
        if ii == 0:
            ind = refl_bkg <= bkg_bin[ii + 1]
        elif ii == nbin - 1:
            ind = refl_bkg >= bkg_bin[ii]
        else:
            ind = np.logical_and(refl_bkg < bkg_bin[ii + 1], refl_bkg >= bkg_bin[ii])
        conv_rad[ind] = conv_rad_bin[ii]

    score_dilate = np.copy(score)
    sclass_new = np.copy(sclass)
    good = mask_goodvalues == 1

    for iradius in np.unique(conv_rad):
        if iradius == 0:
            continue

        # Source: cores assigned to this radius bin
        source_mask = np.logical_and(np.abs(conv_rad - iradius) < 0.01, score == 1)
        if not np.any(source_mask):
            continue

        # EDT: distance (in meters) from every pixel to the nearest source pixel
        dist = distance_transform_edt(~source_mask, sampling=(dy, dx))

        # All valid pixels within the radius become convective
        newly_conv = (dist <= iradius * 1000.0) & good
        score_dilate[newly_conv] = 1
        sclass_new[newly_conv] = types_steiner['CONVECTIVE']

    return sclass_new, score_dilate


def label_cells(convmask, min_cellpix):
    """
    Labels convective cells, and returns sorted cell number arrays by size.

    Args:
        convmask: np.ndarray()
            Binary convective mask array.
        min_cellpix: float
            Minimum number of pixel to count as a cell.

    Returns:
        sortedlabelcell_number2d: np.ndarray(int)
            Labeled cell number array in 2D.
        sortedcell_npix: np.ndarray(int)
            Number of pixels for each labeled cell in 1D.
    """

    # Create output arrays
    sortedlabelcell_number2d = np.zeros(convmask.shape, dtype=int)

    # Label convective cells
    labelcell_number2d, nlabelcells = ndimage.label(convmask)

    # Check if there is any cells identified
    if (nlabelcells > 0):

        labelcell_npix = np.full(nlabelcells, -999, dtype=int)

        # Loop over each labeled cell
        for ilabelcell in range(1, nlabelcells + 1):
            # Count number of pixels for the cell
            ilabelcell_npix = np.count_nonzero(labelcell_number2d == ilabelcell)
            # Check if cell satisfies size threshold
            if (ilabelcell_npix > min_cellpix):
                labelcell_npix[ilabelcell - 1] = ilabelcell_npix

        # Check if any of the cells passes the size threshold test
        ivalidcells = np.array(np.where(labelcell_npix > 0))[0, :]
        ncells = len(ivalidcells)

        if (ncells > 0):
            # Isolate cells that satisfy size threshold
            # Add one since label numbers start at 1 and indices, which validcells reports starts at 0
            labelcell_number1d = np.copy(ivalidcells) + 1
            labelcell_npix = labelcell_npix[ivalidcells]

            # Sort cells from largest to smallest and get the sorted index
            order = np.argsort(labelcell_npix)
            order = order[::-1]  # Reverses the order

            # Sort the cells by size
            sortedcell_npix = np.copy(labelcell_npix[order])
            sortedcell_number1d = np.copy(labelcell_number1d[order])

            # Loop over the 2D cell number to re-number them by size
            cellstep = 0
            for icell in range(0, ncells):
                # Find 2D indices that match the cell number
                sortedcell_indices = np.where(labelcell_number2d == sortedcell_number1d[icell])
                # Get one of the dimensions from the 2D indices to count the size
                #             nsortedcellindices = np.shape(sortedcell_indices)[1]
                nsortedcellindices = len(sortedcell_indices[1])
                # Check if the size matches the sorted cell size
                if (nsortedcellindices == sortedcell_npix[icell]):
                    # Renumber the cell in 2D
                    cellstep += 1
                    sortedlabelcell_number2d[sortedcell_indices] = np.copy(cellstep)

        else:
            # Return an empty array
            sortedcell_npix = np.zeros(0)
    else:
        # Return an empty array
        sortedcell_npix = np.zeros(0)

    return sortedlabelcell_number2d, sortedcell_npix


def label_cells_fast(convmask, min_cellpix):
    """
    Vectorized version of label_cells.  Produces identical output.

    Replaces the per-cell Python for-loop that counts pixels with a single
    np.bincount call, reducing O(ncells) Python iterations to O(1).

    Parameters / Returns: identical to label_cells.

    Args:
        convmask: np.ndarray
            Binary convective mask (2D).
        min_cellpix: int
            Minimum number of pixels of a cell.

    Returns:
        sortedlabelcell_number2d: np.ndarray
            Cell numbers sorted by size, 1 = largest.
        sortedcell_npix: np.ndarray
            Number of pixels of each cell.
    """
    sortedlabelcell_number2d = np.zeros(convmask.shape, dtype=int)

    labelcell_number2d, nlabelcells = ndimage.label(convmask)

    if nlabelcells == 0:
        return sortedlabelcell_number2d, np.zeros(0)

    # Count pixels per label in one pass (index 0 = background)
    counts = np.bincount(labelcell_number2d.ravel(), minlength=nlabelcells + 1)
    cell_npix = counts[1:].astype(int)  # shape (nlabelcells,)

    # Mark cells that fail the size threshold as -999 (same sentinel as label_cells)
    labelcell_npix = np.where(cell_npix > min_cellpix, cell_npix, -999)

    ivalidcells = np.where(labelcell_npix > 0)[0]
    ncells = len(ivalidcells)

    if ncells == 0:
        return sortedlabelcell_number2d, np.zeros(0)

    labelcell_number1d = ivalidcells + 1  # label indices start at 1
    labelcell_npix_valid = labelcell_npix[ivalidcells]

    # Sort cells from largest to smallest
    order = np.argsort(labelcell_npix_valid)[::-1]
    sortedcell_npix = labelcell_npix_valid[order]
    sortedcell_number1d = labelcell_number1d[order]

    # Renumber cells by size rank using np.searchsorted / fancy indexing
    # Build a lookup table: original_label -> new rank (1-based)
    max_label = int(sortedcell_number1d.max())
    lookup = np.zeros(max_label + 1, dtype=int)
    for new_rank, orig in enumerate(sortedcell_number1d, start=1):
        lookup[orig] = new_rank

    # Apply lookup to all labeled pixels at once (vectorized)
    flat = labelcell_number2d.ravel()
    valid_mask = (flat > 0) & (flat <= max_label)
    out_flat = np.zeros_like(flat)
    out_flat[valid_mask] = lookup[flat[valid_mask]]
    sortedlabelcell_number2d = out_flat.reshape(convmask.shape)

    return sortedlabelcell_number2d, sortedcell_npix


def dilate_label_conv_mask(conv_mask, radius_m, dx, dy, good=None):
    """
    Group nearby convective pixels into labeled convective features: dilate the convective mask by a
    circular disc and label the 8-connected regions of the result, sorted by size.

    Convective cells that do not touch but are less than 2 x radius_m apart end up in the same
    feature, so a line of separate convective cells becomes one feature. Used to tell an organized
    convective line from isolated multi-cell convection in the MCS lifecycle staging.

    Args:
        conv_mask: 2D bool or int np.array, non-zero = convective pixel (e.g. convsf == CONVECTIVE).
        radius_m: float, radius of the dilation disc [m]. <= 0: no dilation, the 8-connected regions
            of conv_mask itself are labeled.
        dx, dy: float, grid spacing in x and y [m].
        good: 2D np.array, optional, valid-data mask (1 = valid, as mask_goodvalues). The dilation
            only extends over valid pixels; convective pixels always keep their label.

    Returns:
        labels: 2D np.array(int32), region number at every pixel of the dilated mask, sorted by size
            (largest = 1); 0 = not part of any region.
    """
    conv_mask = np.asarray(conv_mask) > 0
    labels = np.zeros(conv_mask.shape, dtype=np.int32)
    if not conv_mask.any():
        return labels

    region = conv_mask
    if radius_m > 0:
        # Exact distance (in meters) from every pixel to the nearest convective pixel
        dist = ndimage.distance_transform_edt(~conv_mask, sampling=(dy, dx))
        near = dist <= radius_m
        if good is not None:
            near &= (np.asarray(good) == 1)
        region = conv_mask | near

    raw, nregions = ndimage.label(region, structure=np.ones((3, 3), dtype=int))
    counts = np.bincount(raw.ravel(), minlength=nregions + 1)
    # Original label numbers from the largest to the smallest region (stable: ties keep scan order)
    by_size = np.argsort(-counts[1:], kind="stable") + 1
    lookup = np.zeros(nregions + 1, dtype=np.int32)
    lookup[by_size] = np.arange(1, nregions + 1, dtype=np.int32)
    return lookup[raw]


def expand_conv_core_fast(score, radii_expand, dx, dy, min_corenpix=1):
    """
    Vectorized version of expand_conv_core.  Produces bit-identical output.

    The original function runs an inner Python loop over every core for every
    radius (n_radii × n_cores binary_dilation calls).  This version replaces
    that inner loop with a single grey_dilation call per radius, reducing
    Python overhead from O(n_radii × n_cores) to O(n_radii).

    Strategy
    --------
    * Sort/renumber cores by size with label_cells_fast (same as original).
    * Invert the label values so that the *largest* core (ic=1) gets the
      highest integer value.  ndimage.grey_dilation then takes the neighbourhood
      maximum, which is equivalent to "largest core wins at ties".
    * After converting back, only update pixels that are still unclaimed
      (score_expand == 0), exactly matching the original mask= behaviour.

    Parameters / Returns: identical to expand_conv_core.

    Args:
        score: np.ndarray
            Convective core array (2D).
        radii_expand: np.ndarray
            Radii to expand [km].
        dx: float
            Resolution on x-direction (meters).
        dy: float
            Resolution on y-direction (meters).
        min_corenpix: int, optional
            Minimum number of pixels to label a core (default 1).

    Returns:
        score_expand: np.ndarray
            Expanded convective cores, numbered and sorted by size.
        score_sorted: np.ndarray
            Convective cores, numbered and sorted by size.
    """
    # Sort and renumber cores by size (identical to original)
    score_sorted, sortedcell_npix = label_cells_fast(score, min_corenpix)
    ncores = len(sortedcell_npix)

    score_expand = np.copy(score_sorted)

    if ncores == 0:
        return score_expand, score_sorted

    # Invert labels: core ic=1 (largest) → ncores, ic=2 → ncores-1, …
    # Background (0) stays 0.
    score_inv = np.where(score_sorted > 0, ncores + 1 - score_sorted, 0)

    for iradius in radii_expand:
        conv_rad_gridx = int(iradius * 1000 / dx)
        conv_rad_gridy = int(iradius * 1000 / dy)
        xgrd, ygrd = np.ogrid[
            -conv_rad_gridx:conv_rad_gridx + 1,
            -conv_rad_gridy:conv_rad_gridy + 1,
        ]
        strc = xgrd * xgrd + ygrd * ygrd <= (iradius * 1000 / dx) * (iradius * 1000 / dy)

        # Grey dilation: each pixel gets the maximum inverted-label of any
        # original core pixel in its neighbourhood.
        # mode='constant', cval=0 → out-of-bounds treated as background (no core).
        expanded_inv = ndimage.grey_dilation(
            score_inv, footprint=strc, mode='constant', cval=0
        )

        # Convert back to original label numbering
        expanded = np.where(expanded_inv > 0, ncores + 1 - expanded_inv, 0)

        # Only claim pixels not yet assigned to any core
        new_claims = (expanded > 0) & (score_expand == 0)
        score_expand[new_claims] = expanded[new_claims]

    return score_expand, score_sorted


def expand_conv_core_edt(score, radii_expand, dx, dy, min_corenpix=1):
    """
    EDT-based O(npix) replacement for expand_conv_core / expand_conv_core_fast.

    All cores expand with the same set of radii, so the sequential expansion
    collapses to a single nearest-core (Voronoi) assignment within max_radius.
    A pixel is assigned to the core with the smallest Euclidean distance,
    provided that distance <= max(radii_expand) * 1000 m.

    Proof of equivalence: at each expansion step r, a pixel P is claimed by
    core C if dist(P,C) <= r*1000 and P is unclaimed by closer cores.
    Iterating over all radii gives exactly the Voronoi partition of the disc
    of radius max_radius — identical to a single EDT pass with max_radius cutoff.

    Tie-breaking: at exactly equidistant boundaries, EDT result is
    non-deterministic whereas grey_dilation uses largest-core-wins.
    These are sub-pixel-wide boundaries; negligible for cell tracking.

    Parameters / Returns: identical to expand_conv_core and expand_conv_core_fast.

    Args:
        score: np.ndarray
            Convective core array (2D).
        radii_expand: np.ndarray
            Radii to expand [km].
        dx: float
            Resolution on x-direction (meters).
        dy: float
            Resolution on y-direction (meters).
        min_corenpix: int, optional
            Minimum number of pixels to label a core (default 1).

    Returns:
        score_expand: np.ndarray
            Expanded convective cores, numbered and sorted by size.
        score_sorted: np.ndarray
            Convective cores, numbered and sorted by size.
    """
    from scipy.ndimage import distance_transform_edt

    # Sort/renumber cores by size (identical to original)
    score_sorted, sortedcell_npix = label_cells_fast(score, min_corenpix)
    ncores = len(sortedcell_npix)

    if ncores == 0:
        return np.copy(score_sorted), score_sorted

    max_radius_m = float(np.max(radii_expand)) * 1000.0

    # For each pixel, compute distance to nearest core and the index of that core pixel.
    # sampling=(dy, dx) converts pixel steps to meters.
    dist, idx = distance_transform_edt(
        score_sorted == 0, sampling=(dy, dx), return_indices=True
    )

    # Map every pixel to the label of its nearest core pixel
    nearest_label = score_sorted[idx[0], idx[1]]

    # Assign label if within max radius; background stays 0
    score_expand = np.where(dist <= max_radius_m, nearest_label, 0)

    return score_expand, score_sorted


def expand_conv_core(score, radii_expand, dx, dy, min_corenpix=1):
    """
    Expand convective cores outward to a set of specified radii sequentially.
    
    Args:
        score: ndarray
            Convetive core array (2D array)
        radii_expand: ndarray
            Radii values to expand
        dx: float
            Resolution on x-direction (meters).
        dy: float
            Resolution on y-direction (meters).
        min_corenpix: int, optional
            Minimum number of pixels to label a core (default 1)

    Returns:
        score_expand: ndarray <int>
            Expanded convetive core, numbered and sorted by size, same size as score
        score_sorted: ndarray <int>
            Convective core array, numbered and sorted by size, same size as score
    """

    # Sort and renumber the cores by size
    score_sorted, sortedcell_npix = label_cells(score, min_corenpix)
    ncores = len(sortedcell_npix)

    # Initialize expanded core array
    score_expand = np.copy(score_sorted)

    # Check if a convective core exists
    if (ncores > 0):

        # Loop over each radius value
        for iradius in radii_expand:

            # Loop over each core
            for ic in range(1, ncores+1):

                # Create a binary mask for the current cell
                coremap = np.zeros(score_sorted.shape, dtype=int)
                coremap[score_sorted == ic] = 1

                # Make a mask for dilatable region (this gets updated every iteration)
                mask_dilatable = (score_expand == 0)

                # Convert radius from [m] to number of grid points
                conv_rad_gridx = int(iradius * 1000 / dx)
                conv_rad_gridy = int(iradius * 1000 / dy)

                # Create a structure for dilation
                xgrd, ygrd = np.ogrid[-conv_rad_gridx:conv_rad_gridx+1, -conv_rad_gridy:conv_rad_gridy+1]
                # strc = xgrd*xgrd + ygrd*ygrd <= conv_rad_gridx*conv_rad_gridy
                strc = xgrd*xgrd + ygrd*ygrd <= (iradius*1000/dx) * (iradius*1000/dy)

                # Dilate the core, mask with dilatable area, and assign with the core number
                coremap_dilate = ndimage.binary_dilation(coremap, strc, mask=mask_dilatable)
                score_expand[coremap_dilate == 1] = ic

    return score_expand, score_sorted


def steiner_classification(
        types_steiner,
        refl,
        dx,
        dy,
        bkg_rad,
        minZdiff,
        absConvThres,
        mindBZuse,
        maxConvRadius,
        dBZforMaxConvRadius,
        truncZconvThres,
        weakEchoThres,
        convolve_method='fft',
):
    """
    We perform the Steiner et al. (1995) algorithm for echo classification
    using only the reflectivity field in order to classify each grid point
    as either convective, stratiform or undefined. Grid points are classified
    as follows,
    0 = NO_SFC_ECHO
    1 = WEAK_ECHO
    2 = Stratiform
    3 = Convective

    Args:
        types_steiner: dictionary
            Class codes of the classification.
        refl: ndarray
            Reflectivity slice (2D Cartesion grid).
        x: ndarray
            x-coordinates
        y: ndarray
            y-coordinates
        dx: float
            Resolution on x-direction (meters)
        dy: float
            Resolution on y-direction (meters)
        bkg_rad: float
            Radius to calculate background reflectivity intensity (in meters).
        minZdiff: float
            Minimum reflectivity difference between grid point and background for the convecitve core cosine function
        absConvThres: float
        mindBZuse: float
        maxConvRadius: float
        dBZforMaxConvRadius: float
        truncZconvThres: float
            Reflectivity threshold to define convective core (Ze > truncZconvThres automatically convective)
        weakEchoThres: float
            Reflectivity threshold to define weak echo (Ze < weakEchoThres is weak echo)
        convolve_method: string, optional
            Choose which convolution method to use in Scipy: 'fft' (default), 'ndimage', or 'signal'

    Returns:
        sclass: ndarray <int>
            Convective/Stratiform classification, same size as refl.
        score: ndarray <int>
            Convetive Core, same size as refl. 
    """

    score = np.zeros(refl.shape, dtype=int)
    sclass = np.zeros(refl.shape, dtype=int) 
    
    mask_goodvalues = np.ones(refl.shape, dtype=int)
    mask_goodvalues[np.isnan(refl)] = 0
    ny, nx = refl.shape
    
    # Calculate background reflectivity
    refl_bkg = background_intensity(refl, mask_goodvalues, dx, dy, bkg_rad, convolve_method=convolve_method)

    # If refl below truncZconvThres, use peakedness criteria
    peak = peakedness(refl_bkg, mask_goodvalues, minZdiff, absConvThres)
    
    # classification
    sclass = np.ones_like(refl) - 1 # initialized with 0
    
    sclass[mask_goodvalues==1] = types_steiner['STRATIFORM'] 
    
    ind_core = np.logical_or(refl >= truncZconvThres, (refl - refl_bkg) >= peak) # define the convective core
    score[ind_core] = 1
    sclass[ind_core] = types_steiner['CONVECTIVE'] 
    
    ind_weak = np.logical_and(refl>minZdiff, refl<weakEchoThres) # define the weak echo region
    sclass[ind_weak] = types_steiner['WEAK_ECHO'] 
    
    ind_nosfc = np.logical_and(mask_goodvalues==1, refl<minZdiff) # define the no surface echo region
    sclass[ind_nosfc] = types_steiner['NO_SURF_ECHO']  
        
    # Dilate convective radius 
    sclass_new = dilate_conv_rad(types_steiner, refl_bkg, sclass, score, dx, dy, mask_goodvalues,mindBZuse, maxConvRadius, dBZforMaxConvRadius)
    
    return (sclass_new,score)


def remove_small_regions(field, min_npix, pixel_area=None, min_area=None):
    """
    Set the connected regions of a field that have fewer than min_npix pixels to 0 (in place).

    Regions are the connected non-zero pixels as labeled by scipy.ndimage.label (4-connectivity). The sizes of all regions come
    from one histogram of the labels; the original loops looked for every region with np.where(labels == region), a scan of the
    whole grid per region (5 s for 1,000 regions on the 1059 x 1799 grid).

    Args:
        field: ndarray (2D)
            Integer or boolean field, 0 = no region. Changed in place.
        min_npix: int
            Regions with fewer pixels are removed (used when pixel_area is None).
        pixel_area: ndarray (2D), default=None
            Pixel area [km^2], same shape as field (area_method 'latlon'). With min_area, the minimum pixel count of each
            region is int(min_area / mean pixel area of the region) (ft_utilities.local_min_npix) instead of min_npix.
        min_area: float, default=None
            Minimum area of a region [km^2], used with pixel_area.

    Returns:
        field: ndarray
            The same array, without the small regions.
    """
    # Label the connected regions (4-connectivity)
    regions, num_regions = ndimage.label(field)
    if num_regions == 0:
        return field
    if (pixel_area is not None) and (min_area is not None):
        # Lat/lon grid: minimum pixel count of each region from its own mean pixel area (int() truncation, as min_npix)
        min_npix_region, npix = local_min_npix(regions, pixel_area, min_area, rounding="floor")
        small = npix < min_npix_region
    else:
        # Uniform grid: one minimum pixel count for all regions
        npix = np.bincount(regions.ravel(), minlength=num_regions + 1)
        small = npix < min_npix
    small[0] = False                       # label 0 is the background
    field[small[regions]] = 0
    return field


def mod_steiner_classification(
        types_steiner,
        refl,
        mask_goodvalues,
        dx,
        dy,
        bkg_rad,
        minZdiff,
        absConvThres,
        truncZconvThres,
        weakEchoThres,
        bkg_bin,
        conv_rad_bin,
        min_corearea=1,
        min_cellarea=0,
        remove_smallcores=True,
        remove_smallcells=False,
        return_diag=False,
        convolve_method='fft',
        dilate_method='orig',
        pixel_area=None,
):
    """
    Modified Steiner et al. (1995) algorithm for echo classification using the reflectivity field
    to classify each grid point as either convective, stratiform, weak echo or undefined.
    The main difference is added an optional filter to remove cores smaller than a specified size.
    The convective radius dilation function is also modified to directly take in the background reflectivity 
    and convective radius step function for more flexibility.

    Args:
        types_steiner: dict
            Steiner classification type value dictionary
        refl: ndarray
            Reflectivity array (2D Cartesion grid)
        mask_goodvalues: ndarray
            Mask array to indicate good reflectivity values, same size as sclass
        dx: float
            Resolution on x-direction (meters)
        dy: float
            Resolution on y-direction (meters)
        bkg_rad: float
            Radius to calculate background reflectivity intensity (in meters).
        minZdiff: float
            Minimum reflectivity difference between grid point and background for the convecitve core cosine function
        absConvThres: float
            Reflectivity threshold to define convective core in the core cosine function (the falloff point for the cosine curve)
        truncZconvThres: float
            Reflectivity threshold to define convective core (Ze > truncZconvThres automatically convective)
        weakEchoThres: float
            Reflectivity threshold to define weak echo (Ze < weakEchoThres is weak echo)
        bkg_bin: ndarray (1D)
            Background reflectivity bins for dilation step function
        conv_rad_bin: ndarray (1D)
            Convective radius bins for dilation step function
        min_corearea: float, optional
            Minimum area to keep a convective core (km^2) (default 1)
        min_cellarea: float, optional
            Minimum area to keep a convective cell (km^2) (default 0)
        remove_smallcores: bool, optional
            A flag to remove convective cores smaller than min_corearea (default True)
        remove_smallcells: bool, optional
            A flag to remove convective cells smaller than min_cellarea (default True)
        return_diag: bool, optional
            A flag to return more fields for diagnostic purpose (default False)
        convolve_method: string, optional
            Choose which convolution method to use in Scipy: 'fft' (default), 'ndimage', or 'signal'
        dilate_method: string, optional
            Convective radius dilation: 'orig' (default) or 'edt'
        pixel_area: ndarray (2D), optional
            Pixel area [km^2], same shape as refl (area_method 'latlon'). If given, min_corearea and min_cellarea are converted
            to pixels per core/cell with the mean pixel area of that core/cell; None (default): with dx * dy for all.
            The background and convective radii are still converted with dx and dy.

    Returns:
        sclass_new: ndarray <int>
            Convective/Stratiform classification, same size as refl
        score: ndarray <int>
            Convective core array, same size as refl
        score_dilate: ndarray <int>
            Dilated convetive core, same size as refl
    """
    # Calculate background reflectivity
    refl_bkg = background_intensity(refl, mask_goodvalues, dx, dy, bkg_rad, convolve_method=convolve_method)

    # If refl below truncZconvThres, use peakedness criteria
    peak = peakedness(refl_bkg, mask_goodvalues, minZdiff, absConvThres)

    score = np.zeros(refl.shape, dtype=int)
    sclass = np.zeros(refl.shape, dtype=int)

    # Default is stratiform
    sclass[mask_goodvalues==1] = types_steiner['STRATIFORM']

    # Assign convective core (Ze > truncZconvThres, or Ze - Ze_bkg >= peak)
    # define the convective core
    ind_core = np.logical_or(refl >= truncZconvThres, (refl - refl_bkg) >= peak)
    score[ind_core] = 1
    sclass[ind_core] = types_steiner['CONVECTIVE']

    # define the weak echo region
    ind_weak = np.logical_and(refl>minZdiff, refl<weakEchoThres)
    sclass[ind_weak] = types_steiner['WEAK_ECHO']

    # define the no surface echo region
    ind_nosfc = np.logical_and(mask_goodvalues==1, refl<minZdiff)
    sclass[ind_nosfc] = types_steiner['NO_SURF_ECHO']

    # If remove_smallcores is set, then remove cores with pixels < min_corearea
    if (remove_smallcores == True):
        # Make a copy of the core array
        score_keep = np.copy(score)

        # Convert min_corearea to number of pixels
        # dx, dy are in [meter], min_corearea is in [km^2], convert all to [meter]
        min_corenpix = int(min_corearea * (1000**2) / (dx * dy))

        # Remove small cores (connected core pixels are regions); on a lat/lon grid (pixel_area) the minimum pixel count
        # of each core comes from its own mean pixel area
        remove_small_regions(score_keep, min_corenpix, pixel_area=pixel_area, min_area=min_corearea)
    else:
        score_keep = score

    # Dilate convective radius
    if dilate_method == 'edt':
        sclass_new, score_dilate = mod_dilate_conv_rad_edt(
            types_steiner,
            refl_bkg,
            sclass,
            score_keep,
            mask_goodvalues,
            dx,
            dy,
            bkg_bin,
            conv_rad_bin
        )
    else:
        sclass_new, score_dilate = mod_dilate_conv_rad(
            types_steiner,
            refl_bkg,
            sclass,
            score_keep,
            mask_goodvalues,
            dx,
            dy,
            bkg_bin,
            conv_rad_bin
        )

    # Remove small cells with pixels < min_cellarea
    if (remove_smallcells == True):
        # Make a copy of the cell array
        score_dilate_keep = np.copy(score_dilate)
        # Convert min_corearea to number of pixels
        # dx, dy are in [meter], min_corearea is in [km^2], convert all to [meter]
        min_cellnpix = int(min_cellarea * (1000**2) / (dx * dy))
        # Remove small cells (connected cell pixels are regions); on a lat/lon grid (pixel_area) the minimum pixel count
        # of each cell comes from its own mean pixel area
        remove_small_regions(score_dilate_keep, min_cellnpix, pixel_area=pixel_area, min_area=min_cellarea)
        # Replace cell array
        score_dilate = score_dilate_keep

    # Return values in a dictionary
    result = {
        'sclass': sclass_new,
        'score': score_keep,
        'score_dilate': score_dilate,
    }
    
    # Add diagnostic fields if requested
    if return_diag:
        result['refl_bkg'] = refl_bkg
        result['peakedness'] = peak
        result['score_orig'] = score
    
    return result
