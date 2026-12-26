import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as clrs
import matplotlib.pylab as pl
import numpy as np
from numpy.linalg import det
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord, Angle
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel, proj_plane_pixel_scales
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.stats import sigma_clipped_stats
from regions import LineSkyRegion, CircleSphericalSkyRegion
from scipy.signal import find_peaks
import scipy.stats as stat
from scipy.spatial.distance import mahalanobis
import csv
import time
import os
import warnings


# Supress warnings 
# (this program produces division by zero warnings but automatically takes care of them)
warnings.filterwarnings("ignore")
mpl.rcParams['hatch.linewidth'] = 0.6  # Change hatch linewidth.

plots = True
flux_plots = True


# Import and open the fits file.

vfile = '../Data/Visible/30DorC_SII_c.fits' 
vhdu = fits.open(vfile)[0]
vwcs = WCS(vhdu.header)
vdata = vhdu.data

file = '../Data/reproj_obs/merged_im.fits'
hdu = fits.open(file)[0]
wcs = WCS(hdu.header).dropaxis(2).dropaxis(2)
data = hdu.data[0][0] 

shape = data.shape # Find the shape of the data table.

# Smooth the data with a gaussian kernel.
gauss_kernel = Gaussian2DKernel(3)
smoothed_data = convolve(data,gauss_kernel)

clean = True

# Define a fading colormap for heatmap overlaying.
plasma = pl.cm.plasma
fading_plasma = plasma(np.arange(plasma.N))
fading_plasma[:,-1] = np.linspace(0, 1, plasma.N)
fading_plasma = clrs.ListedColormap(fading_plasma)

bins=1000

def fmt(x):
    s = f"{x:.1f}"
    if s.endswith("0"):
        s = f"{x:.0f}"
    return rf"{s} \%" if plt.rcParams["text.usetex"] else f"{s} %"

def taxicab(a,b):
    """
    Compute the taxicab metric between two pixels a and b.

    Parameters
    ----------
    a : n x 1 array
        one pixel
    b : n x 1 array
        the other pixel

    Returns
    -------
    float
        The taxicab distance between a and b.
    """
    return np.sum(np.abs(a - b))

def euclidean(a, b):
    """
    Compute the Euclidean metric between two pixels a and b.

    Parameters
    ----------
    a : n x 1 array
        one pixel
    b : n x 1 array
        the other pixel
    Returns
    -------
    float
        The Euclidean distance between a and b.
    """
    return np.sqrt(np.sum((a - b)**2))

def lineToPoints(data, line, n, min_thresh):
     """
     Translates a line on the image in skycoords into a set of pixels.
    
     Parameters
     ----------
     data : n x n array
         An array of pixel values.
     line : LineSkyRegion
         The line which will be converted.
     n : int (> 0)
         The number of points to evaluate along the line.
     min_thresh : float
         The minimum pixel value at which a quality flag of 0 will be granted
    
     Returns
     -------
     points : n x 2 array
         pixel postitions at which the image was evaluated
     values : n x 1 array
         pixel values corresponding the positions in the points array.
     q_flag : {0,1}
         A flag which gives information about the corresponding point.
     """
     # Convert the start and end points of the line into pixel coordinates.
     x0= line.start.to_pixel(wcs)[0]
     y0= line.start.to_pixel(wcs)[1]
     x1 = line.end.to_pixel(wcs)[0]
     y1 = line.end.to_pixel(wcs)[1]
     
     d = np.sqrt((x1-x0)**2  + (y1-y0)**2) # The length of the line.
     t_arr = np.linspace(0, d, n) # Quantised parametrised argument of the line.
     
     # If we try to evaluate more points than are on the line, throw a warning
     # and set the number of points to the maximum possible.
     if n > taxicab(np.array([x0,y0]), np.array([x1, y1])):
         print("\nWARNING: Number of evaluations is larger than the number of pixels along the line. \n" +
               "\t\t The number of evaluations will be decreased to the maximum possible instead \n"
               +f"\t\t (n = {abs(int(np.min([np.round(x1 - x0), np.round(y1 - y0)])))}).")
         n = abs(int(taxicab(np.array([x0,y0]), np.array([x1, y1]))))
    
     theta = np.atan2(y1-y0, x1-x0) # Find the angle of the line w.r.t the RA axis.
     
     # Create an array of the points being evaluated
     points = [(int(x0 + t*np.cos(theta)), int(y0 + t*np.sin(theta))) for t in t_arr]
     values = [data[y][x] for (x,y) in points] # Array of pixel values at points.
     
     # If the largest pixel value is below a threshold, assign a quality flag of 1.
     if np.amax(values) < min_thresh:
         q_flag = 1
     else:
         q_flag = 0 # If the maximum value is above that threshold, the quality flag is 0.
     
     # Return the points, their values and their quality flags.
     return points, values, q_flag 

def intercept(p1, m1, p2, m2):
    """
    Find the interception points of two lines, given a point on each line and 
    the slope of each line.

    Parameters
    ----------
    p1 : 2 x 1 array.
        A point on line 1.
    m1 : float
        Slope of line 1.
    p2 : 2 x 1 array.
        A point on line 2.
    m2 : float
        The slope of line 2.

    Returns
    -------
    2 x 1 array
        The intersection point between line 1 and line 2.
    """
    
    # Line 1 goes through (x1,y1) and line 2 goes through (x3, y3).
    x1 = p1[0]
    y1 = p1[1]
    x3 = p2[0]
    y3 = p2[1]
    
    # For information on this technique, see
    # https://en.wikipedia.org/wiki/Line%E2%80%93line_intersection
    # Where the notation px = det(A)/det(W), py = det(B)/det(W)
    # Has been adopted for convenience in this section.

    W11 = det(np.array([[x1, 1],[x1+1, 1]]))
    W12 = det(np.array([[y1, 1],[y1+m1, 1]]))
    W21 = det(np.array([[x3, 1],[x3+1, 1]]))
    W22 = det(np.array([[y3, 1],[y3+m2, 1]]))
    
    W = np.array([[W11, W12],[W21, W22]])
    
    A11 = det(np.array([[x1, y1],[x1+1, y1+m1]]))
    A12 = det(np.array([[x1, 1],[x1+1, 1]]))
    A21 = det(np.array([[x3, y3],[x3+1, y3+m2]]))
    A22 = det(np.array([[x3, 1],[x3+1, 1]]))
    
    A = np.array([[A11, A12],[A21, A22]])
    
    B11 = det(np.array([[x1, y1],[x1+1, y1+m1]]))
    B12 = det(np.array([[y1, 1],[y1+m1, 1]]))
    B21 = det(np.array([[x3, y3],[x3+1, y3+m2]]))
    B22 = det(np.array([[y3, 1],[y3+m2, 1]]))
    
    B = np.array([[B11, B12],[B21, B22]])

    px = det(A)/det(W)
    py = det(B)/det(W)
    
    # If the intersection is outside of the image, then return a NaN value.
    if px < 0 or px > data.shape[0] or py < 0 or py > data.shape[1]:
        return [np.nan, np.nan]
    else:
        return np.array([px, py])

def mergeTrials(path):
    """
    Sum the intersection heatmaps from multiple trials. This increases the number
    of intersections while preventing that increase from producing more contaminators.

    Parameters
    ----------
    path : string
        The directory in which the csv files containing intersection points are stored.

    Returns
    -------
        None. This function also plots the heatmap.
    """

    global sfacty # (y dimension of image) / (y dimension of heatmap).
    global sfactx # (x dimension of image) / (y dimension of heatmap).
    global sum_hist # sum of intersection heatmaps.
    hists = [] # Array to store heatmaps
    n_trials = len([file for file in os.listdir(path)]) # Number of trials in path
    for file in os.listdir(path):
        if os.path.isfile(f"{path}/{file}"):
            with open(f"{path}/{file}","r") as h:
                h_data = csv.reader(h)
                hist = np.array([row for row in h_data]).astype(np.float16)
                hists.append(hist) # Append all histograms into one list.
    
    sum_hist = np.sum(hists, axis=0) # Sum of all histograms.
    
    # The position of the pixel with maximum value.
    t_max_pixel = np.array([int(np.argmax(sum_hist)%(sum_hist.shape[1])),
                 int((np.argmax(sum_hist))/sum_hist.shape[0])])
    
    radius_px = np.median([euclidean(t_max_pixel*sfactx, np.array(edge_px)) for edge_px in edge_points])
    radius_px_std = np.std([euclidean(t_max_pixel*sfactx, np.array(edge_px)) for edge_px in edge_points])
    radius_sc = proj_plane_pixel_scales(wcs)[0]*radius_px
    radius_sc_std = proj_plane_pixel_scales(wcs)[0]*radius_px_std
    
    with open("../Data/Radii/radii.csv", 'a') as csvFile:
        csvFile.write(f"{radius_sc}\n")
    
    # Skycoord position of the pixel of largest value.
    t_centre_sc = pixel_to_skycoord((t_max_pixel[1]+0.5)*sfactx, (t_max_pixel[0]+0.5)*sfacty, wcs=wcs)
    print(f"Predicted Centre of SNR (Sum of {n_trials} Trials): " +
          f"{t_centre_sc.to_string('hmsdms',fields=3, precision=3)}")
    
    # Save the position of the maximal pixel in a csv file.
    with open('../Data/Intersections/Merged/merged_intersections.csv', 'ab') as merging_file:
        np.savetxt(merging_file, [[t_centre_sc.ra.value, t_centre_sc.dec.value]], delimiter=',', newline='\n')
    
    # Delete all of the trials and start anew.
    for file in os.listdir(path):
        if os.path.isfile(f"{path}/{file}"):
            os.remove(f"{path}/{file}")
    
    
    
def gaussianFit(c_path):
    """
    Get uncertainty statistics on the centre location of the SNR.
    Parameters
    ----------
    c_path : String
        Path of the csv file containing predicted locations of centres.
    Returns
    -------
    Nothing, this function plots confidence intervals.
    """
    
    global avg_sc
    global avg_px
    
    ctrs_sc = [] # Skycoord centre positions
    ctrs_px = [] # Pixel centre positions
    
    # Read in centres from the file containing them.
    with open(c_path, 'r') as file:
        centres = csv.reader(file)
        for row in centres:
            ctr_sc = SkyCoord(ra=row[0], dec=row[1], unit='deg', frame='icrs')
            ctrs_sc.append(ctr_sc)
            ctrs_px.append(ctr_sc.to_pixel(wcs=wcs)) # Convertt pixel centres to Skycoords
            
    # Calculate the average centre position and its standard deviation,
    # in both pixel coordinates and Skycoords.
    avg_px = np.mean(ctrs_px, axis=0) + [0.5,0.5]
    std_px = np.std(ctrs_px, axis=0)
    avg_sc = pixel_to_skycoord(avg_px[1], avg_px[0], wcs=wcs)
    std_sc = std_px*proj_plane_pixel_scales(wcs)
    
    margin = 100 # How far around the centre of the SNR should statistics be evaluated?
    
    # Calculate the covariance matrix of the SNR centre distribution.
    covar = np.cov(m=np.array(ctrs_px)[:,1], y=np.array(ctrs_px)[:,0])
    inv_covar = np.linalg.inv(covar) # Find the inverse covariance matrix.

    
    # Create a coordinate system to plot confidence intervals on.
    x = np.linspace(avg_px[1] - margin, avg_px[1] + margin,bins+1)
    y = np.linspace(avg_px[0] - margin, avg_px[0] + margin,bins+1)
    
    xx,yy = np.meshgrid(x,y)
    points_ravel = list(zip(yy.ravel(), xx.ravel()))
    
    # Plot the uncertainties
    gfig = plt.figure(dpi=800, figsize=(7.5,7.5))
    gax = gfig.add_subplot(projection=vwcs)
    # Calculate the mahalanobis distance up to a certain euclidean distance
    # around the predicted centre (see margin variable).
    z = [mahalanobis(avg_px, point, inv_covar) for point in points_ravel]
    z = np.reshape(z, [bins+1, bins+1])
    cp = 2*stat.norm.cdf(z) - 1 # Cumulative probability
    cp_perc = cp*100 # Cumulative probability as a percentage.
    
    # Plot contours of equal cumulative probability.
    contours = gax.contour(x, y, cp_perc, colors='lime', levels=[25,50,75,95,99], zorder=10,
                           transform=gax.get_transform(wcs))
    gax.clabel(contours, contours.levels, fontsize=8, colors='cyan')
    
    # Overlay an image of the centre of the SNR in visible
    gax.imshow(vdata, origin='lower', cmap=fading_plasma,norm=clrs.LogNorm(vmin=1e1,vmax=4e3))
    #gfig.colorbar(mappable=hist, ax=gax)

    # Set some plotting parameters
    gax.set_xlim(900,1100)
    gax.set_ylim(850,1050)
    gax.set_facecolor('k')
    gax.set_aspect('equal')
    gax.set_ylabel('Dec (J2000)')
    gax.set_xlabel('RA (J2000)')
    gax.set_title("Position of the SNR Centre")
    
    # Print out the location of the predicted centre in ICRS coordinates.
    print("\n")
    print(f"Predicted Centre of SNR (Final) = {avg_sc.to_string('hmsdms',fields=3,precision=1)}")
    print(f"Uncertainty: ±{std_sc[0]*3600:.2f}\" ±{std_sc[1]*3600:.2f}\"")
    
def findBubbleEdge(peak_indices, values):
    """
    SUMMARY.

    Parameters
    ----------
    peak_indices : 2 x 1 array.
        The indices of the two peaks along some chord.
    values : 2 x 1 array.
        The pixel values along the same chord.

    Returns
    -------
    2 x 1 array
        Index at which the bubble edges break above the noise floor.
    noise_med : float
        Pixel value of the noise floor.
    """
    
    # The index of the "left" peak and "right" peak.
    peak0_idx = np.amin(peak_indices)
    peak1_idx = np.amax(peak_indices)
    
    # Sigma clipped statistics (i.e. statistics of the noise).
    noise_mu, noise_med, noise_std = sigma_clipped_stats(values, sigma_lower=0, sigma_upper=3)
    
    # Begin by assuming the edge and peak indices are the same
    edge0_idx = peak0_idx
    edge1_idx = peak1_idx
    
    # Walk down the peak until the point breaks through the noise floor.
    while values[edge0_idx] > noise_med + np.sqrt(noise_med):
        edge0_idx -= 1
    while values[edge1_idx] > noise_med + np.sqrt(noise_med):
        edge1_idx += 1
    # The index at which it breaks above the noise floor is one before it breaks
    # below the floor. Return this along with the value of the floor used.
    return np.array([edge0_idx+1, edge1_idx-1]), noise_med
    
    
N_trials = 1 # Number of heatmaps to sum to find a centre estimate.
M_trials = 1 # Number of centre estimates to find.
for b in range(M_trials):
    for a in range(N_trials):
        t_start = time.time() # Get the start time
        
        n_points = 2 #Number of points to draw chords between
        
        x_arr = [] # Array to store x-coordinates of points.
        y_arr = [] # Array to store y-coordiantes of points.
        
        # Generate random points along the edge of the image
        for c in range(n_points):
            side = np.random.randint(0,4) # Use (0,3) for no points on bottom edge.
            
            offset = 5
            # If a certain side is picked, pick a random coordinate along that side.
            match side:
                case 0:
                    x = shape[1] - offset
                    y = np.random.randint(offset, shape[0] - offset)
                case 1:
                    y = shape[0] - offset
                    x = np.random.randint(offset, shape[1] - offset)
                case 2:
                    x = offset
                    y = np.random.randint(offset, shape[0] - offset)
                    if y <= 200 - 2.5*50: # See ChordShadow.py
                        x = np.nan
                        y = np.nan
                case 3:
                    y = offset
                    x = np.random.randint(offset, shape[1] - offset)
                    if x <= 257 - 90: # See ChordShadow.py
                        x = np.nan
                        y = np.nan

                
            x_arr.append(x)
            y_arr.append(y)
        
        t_points = time.time()
        # Print how long it took to generate the points
        print(f"Points Generated ({t_points - t_start:.2f} seconds)")
        
        point_arr = np.array([x_arr, y_arr]).T # Point array as pixels
        point_arr = point_arr[~np.isnan(point_arr[:,0])] # Remove points in the chord shadow.
        # Point array as Skycoords.
        sc_arr = [pixel_to_skycoord(x_pix, y_pix, wcs=wcs) for (x_pix, y_pix) in point_arr]
        
        # Indices which describe the start and end point of each coord.
        # Notably, if (i,j) is an index, the index (j,i) is equivalent and thus forbidden.
        se_indices = [(i,j) for i in range(len(sc_arr)) for j in range(i+1,len(sc_arr))]
        
        # Start and end points of the chords in pixel-coordinates and Skycoords.
        start_end = np.array([(point_arr[i], point_arr[j]) for (i,j) in se_indices])
        start_end_sc = np.array([(sc_arr[i], sc_arr[j]) for (i,j) in se_indices])
        
        # Get the taxicab distance between the start and end of the chord.
        dist_start_end = [taxicab(point_arr[i], point_arr[j]) for (i,j) in se_indices]
        
        # Throw out any points which close enough to be on the same side
        # for their chord to miss the bubble.
        taxicab_filter = dist_start_end > np.max(shape)*0.75
        t_taxicab = time.time()
        # Print how long it took to create the taxicab filter.
        print(f"Taxicab Filter Created ({t_taxicab - t_points:.2f} seconds).")
        
        se_sc_filt = np.array(start_end_sc)[taxicab_filter] # Filtered points.
        
        lines = []
        sky_lines_index = 0
        # Generate LineSkyRegions from the chords.
        lines = [LineSkyRegion(start,end) for (start,end) in se_sc_filt]
        
        line_index = 0
        prom = 1
        dist = 25
        height= 1.5
        bsct_indices = []
        bsct_pixels = []
        line_points =  []
        edge_points = []
        for line in lines: # For every chord...
            # evaluate a number of pixels along that chord and get its quality.
            points, values, quality = lineToPoints(smoothed_data, line, 200, min_thresh=1.5)
            line_points.append(points) # Save the line as a set of points.

            if quality != 0: # Delete low-quality chords.
                lines = np.delete(lines, line_index)
            else: # Find the indices of high-quality chords.
                peak_indices, _ = find_peaks(x=values, prominence=prom,
                                             distance=dist)
                if len(peak_indices) != 2: # If there is more than one peak...
                    lines = np.delete(lines, line_index) # delete that chord.
                else: # Find the bisection point of the chord.
                    
                    print("saving line")
                    # Find the position of the bleeding edge of the bubble.
                    edge_indices, noise_med = findBubbleEdge(peak_indices, values)
                    # Save edge location in an array.
                    edge_points.append(np.array(points[int(edge_indices[0])]))
                    edge_points.append(np.array(points[int(edge_indices[1])]))
                    
                    
                    n_pix = range(len(points))
                    bsct_index = int(np.sum(edge_indices)/2)
                    bsct_indices.append(bsct_index)
                    bsct_pixels.append(points[bsct_index])
                    
                    # Plot the pixel values along the chord and display both
                    # the peaks of the bubble's shell and the bisection between them.
                    if flux_plots == True:
                        fig, ax = plt.subplots(dpi=800)
                        ax.plot(n_pix, values, c='r', linewidth=0.5)
                        ax.fill_between(n_pix, values-np.sqrt(values), values+np.sqrt(values), facecolor='k',
                                        alpha=0.1)
                        #ax.set_title(f"Line {line_index}: ({line.start.ra.value:.2f}, {line.start.dec.value:.2f}) deg"
                        #             + fr" $\to$ ({line.end.ra.value:.2f}, {line.end.dec.value:.2f}) deg")
                        ax.set_xlabel("Point Index")
                        ax.set_ylabel("Counts per pixel")
                        
                        ax.scatter(edge_indices, [values[p] for p in edge_indices], 
                                   marker='^', c='k', zorder=10, linewidth=1,
                                   label='Location of SNR Shell')
                    
                        ax.scatter(bsct_index, values[bsct_index], 
                                   marker='v', facecolor='none', edgecolor='k', zorder=10,
                                   linewidth=1, label='Location of Bisector')
                        
                        ax.legend()
                    
                    line_index += 1 # Move on to the next chord.
                    
        t_bsct = time.time()
        # Print how long it took to generate bisectors.
        print(f"Bisectors Generated ({t_bsct-t_taxicab:.2f} seconds)")
        
        # The pixel positons of each line.
        line_pixels = [line.to_pixel(wcs=wcs) for line in lines]
        
        # Plot the chords onto an image of the X-ray data.
        if plots == True:
            fig = plt.figure(dpi=800)
            ax = fig.add_subplot(projection=wcs)
            ax.set_facecolor('k')
            ax_ra = ax.coords['ra']
            ax_dec = ax.coords['dec']
            ax_dec.set_axislabel('Dec (J2000)', size=8)
            ax_ra.set_axislabel('RA (J2000)', size=8)
            #ax.set_title("Random Chords on 30 Dor C SNR")
            im = ax.imshow(smoothed_data, origin='lower', norm=clrs.LogNorm(vmin=1, vmax=8), cmap='hot')
            ax.scatter(start_end.T[0], start_end.T[1], s=10, c='cyan', marker='x', linewidth=0.6)
            #cbar = fig.colorbar(mappable=im, label="Counts")
            
            shadow_width = 8
            # Draw the chord shadow (See ChordShadow.py for values).
            x_fill = np.linspace(0,257 - 90,100)
            y_fill = np.linspace(0,shadow_width,100)
            ax.fill_between(x_fill, 0, shadow_width, hatch='///////', facecolor='none', edgecolor='none',
                            hatchcolor='r')
            ax.fill_between(y_fill, 0, 200 - 2.5*50, hatch='///////', facecolor='none', edgecolor='none',
                            hatchcolor='r')
            ax.tick_params(color='w', direction='in', axis='both', labelsize=7, width=0.5)
            
            print(edge_points)
            
            ax.scatter(np.array(edge_points)[:,0], np.array(edge_points)[:,1], s=10,
                        color='lime', linewidth=0.6, zorder=10, marker='x')
            
        
            line_index = 0
            for line in line_pixels:
                print(line)
                line.plot(ax=ax, linewidth=0.5, color='w', alpha=0.5)
            
        #ax.scatter(np.array(bsct_pixels).T[0], np.array(bsct_pixels).T[1], c='lime',
        #           zorder=10, s=10, marker='x', linewidth=0.5)
        
        # Get the remaining start and end points.
        se_rmn = np.array([[skycoord_to_pixel(coords=line.start,wcs=wcs), 
                   skycoord_to_pixel(coords=line.end,wcs=wcs)] for line in lines])
        
        # Calculate the slope of each chord.
        slopes = np.array([(se[1][1] - se[0][1])/(se[1][0] - se[0][0]) for se in se_rmn])
        # Calculate the slope of the bisector of each chord.
        bsct_slopes = -1/slopes
        
        # # Plot the bisectors onto the image of the X-ray data.
        # if plots == True:
        #     for i in range(len(lines)):
        #         ax.axline(bsct_pixels[i], slope=bsct_slopes[i], c='lime', linewidth=0.5,
        #                   zorder=0, alpha=0.5)
        
        # # A list describing each bisector in the form (point, slope).
        # pm_lines = tuple(zip(bsct_pixels, bsct_slopes))
        # # An index describing each bisector, (i,j) is equivalent to (j,i) and is thus forbidden.
        # pair_indices = [(i,j) for i in range(len(pm_lines)) for j in range(i+1, len(pm_lines))]
        # isct_points = []
        # for (i,j) in pair_indices: # Find the intersection points of every chord.
        #     isct_point = intercept(bsct_pixels[i], bsct_slopes[i], bsct_pixels[j], bsct_slopes[j])
        #     # Plot these intersection points onto the X-ray data.
        #     if plots == True:
        #         ax.scatter(isct_point[0], isct_point[1], color='fuchsia', marker='x', s=10,
        #                    linewidth=0.8, zorder=10, alpha=0.5)
        #     isct_points.append(isct_point)
        # isct_points = np.array(isct_points) # Array of the intersection points.
        # Plot a heatmap of the intersection density.
        # if plots == True:
        #     print("Plotting...")
        #     hfig = plt.figure(dpi=800)
        #     hax = hfig.add_subplot(projection=wcs)
            
        #     im = hax.imshow(smoothed_data, origin='lower', norm=clrs.LogNorm(vmin=1, vmax=8),
        #                     cmap='Greys_r')
    
        #     hist = hax.hist2d(isct_points.T[0], isct_points.T[1], cmap=fading_plasma, bins=bins,
        #                range=((0, data.shape[0]),(0, data.shape[1])), norm=clrs.LogNorm())
            
        #     cbar = hfig.colorbar(hist[3], ax=hax, label="Number of Intersections")
        #     hax.set_facecolor('k')
        #     hax.set_title('Bisector Intersection Heatmap')
        #     hax.set_ylabel('Dec (J2000)')
        #     hax.set_xlabel('RA (J2000)')
        # else:
        #     # If we don't want to plot the histogram, we still at least need the hsitogram array.
        #     hist = np.histogram2d(isct_points.T[0], isct_points.T[1], bins=bins, range=((0, data.shape[0]),(0, data.shape[1])))
            
#         t_end = time.time()
        
#         max_pixel = np.array([int(np.argmax(hist[0])%(hist[0].shape[1])), 
#                      int((np.argmax(hist[0]))/hist[0].shape[0])])
        
#         sfactx = data.shape[0]/bins
#         sfacty = data.shape[1]/bins
        
#         if plots == True:
#             # Plot the predicted centre of the SNR onto the X-ray data.
#             hax.scatter((max_pixel[1]+0.5)*sfactx, (max_pixel[0]+0.5)*sfacty, marker='o', linewidth=1,
#                         alpha=1, facecolor='none', edgecolor='r')
        
#         # Print the run time of the trial and the centre it predicts.
#         print(f"Run Time: {t_end - t_start:.2f} seconds.")
#         centre_sc = pixel_to_skycoord((max_pixel[1]+0.5)*sfactx, (max_pixel[0]+0.5)*sfacty, wcs=wcs)
#         print("Predicted Centre of SNR: " +
#               f"{centre_sc.to_string('hmsdms',fields=3, precision=3)}")
        
#         # Save the predicted centre of the SNR into a csv file.
#         np.savetxt(f'../Data/Intersections/{int(time.time())}_{n_points}.csv', hist[0], delimiter=',', newline='\n')

#     # Add many heatmaps together and find the predicted centre.
#         mergeTrials("../Data/Intersections") 
    
# # Find the average predicted centre and calculate uncertainty statistics.
# gaussianFit("../Data/Intersections/Merged/merged_intersections.csv")

radii = np.array([])
with open("../Data/Radii/radii.csv", 'r') as rFile:
    for row in rFile:
        radii = np.append(radii, float(row))

radii_mu = np.mean(radii)
radii_std = np.std(radii)
        
# Plot the circle which we predict is the projection of the SNR.
# bfig = plt.figure(dpi=800)
# bax = bfig.add_subplot(projection=wcs)

# ax_ra = bax.coords['ra']
# ax_dec = bax.coords['dec']

# Create a circular region with the radius and centre which we predict.
# bubble_circle = CircleSphericalSkyRegion(avg_sc, Angle(angle=radii_mu, unit='deg'))

# Plot this circle in skycoords.
# bubble_circle.to_pixel(wcs=wcs, boundary_distortions=True, n_vertices=1000,
# ).plot(ax=bax, color='k', lw=0.5)

# Plot all of the edges which were detected, this is act as a quick visual check.
# bax.scatter(avg_px[1], avg_px[0], marker='x', linewidth=0.5,
#             alpha=1, color='k')

# bax.yaxis.set_label_coords(-0.1,0.1)
# ax_dec.set_axislabel('Dec (J2000)', size=8, minpad=-1)
# ax_ra.set_axislabel('RA (J2000)', size=8)
# bax.tick_params(color='k', direction='in', axis='both', labelsize=7, width=0.5)

# pad = 10

# # Annotate what the angular radius of the SNR is.
# bax.arrow(avg_px[1]-pad, avg_px[0]-pad, -radii_mu/(np.sqrt(2)*proj_plane_pixel_scales(wcs)[1])+1.5*pad, 
#           -radii_mu/(np.sqrt(2)*proj_plane_pixel_scales(wcs)[0])+1.5*pad, color='k', linewidth = 0.5,
#           head_width=2, head_length=4, length_includes_head=True, label=f"{radii_mu*60:.2f}'")

# bax.text(s=f"{radii_mu*60:.2f}'", x=avg_px[1]-radii_mu/(np.sqrt(2)*proj_plane_pixel_scales(wcs)[0])/2 + pad,
#              y=avg_px[0]-radii_mu/(np.sqrt(2)*proj_plane_pixel_scales(wcs)[0])/2 - pad, size=7, color='k',
#              fontfamily="serif")

# # Denote the centre of the SNR.
# bax.scatter(np.array(edge_points)[:,0], np.array(edge_points)[:,1], s=2.5,
#             facecolor='None', edgecolor='fuchsia', alpha=0.25)

# X = range(smoothed_data.shape[1])
# Y = range(smoothed_data.shape[0])

# # Plot contours around the SNR.
# bax.contour(X, Y, smoothed_data, colors='r', vmin=1, vmax=10,
#             linewidths=0.3, levels=750)
# #im = bax.imshow(smoothed_data, origin='lower', norm=clrs.LogNorm(vmin=1, vmax=8), cmap='hot')
# #ax.scatter(start_end.T[0], start_end.T[1], s=10, c='cyan', marker='x', linewidth=0.2)
# bax.set_aspect('equal')

# # SN 1987A has very dense contours, so denote what this is to prevent confusion.
# bax.text(s="SN 1987A", x=285, y=30, color='r', size=7, fontfamily='serif')
    
# print(f"Angle Subtended: ({radii_mu*60:.3f} ± {radii_std*60:.3f})'.") 
    