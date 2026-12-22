import matplotlib.pyplot as plt
import matplotlib.colors as clrs
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.convolution import Gaussian2DKernel, convolve
import matplotlib as mpl

mpl.rcParams['hatch.linewidth'] = 0.4  # previous pdf hatch linewidth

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

fig = plt.figure(dpi=800)
ax = fig.add_subplot(projection=wcs)
ax.set_facecolor('k')
ax.set_ylabel('Dec (J2000)')
ax.set_xlabel('RA (J2000)')
im = ax.imshow(smoothed_data, origin='lower', norm=clrs.LogNorm(vmin=1, vmax=8), cmap='Greys_r')

ax.axline([50,200], slope=2.5, c='r', linewidth=0.5,
          zorder=0,)
y_icpt = 200 - 2.5*50
ax.axline([257,90], slope=1, c='r', linewidth=0.5,
          zorder=0)
x_icpt = 257 - 90

#ax.plot([0,0], [0,y_icpt], c='r', linewidth=1)
#ax.plot([x_icpt,0], [0,0], c='r', linewidth=1)
#ax.plot([5,5], [5,y_icpt], c='r', linewidth=1)
#ax.plot([x_icpt,5], [5,5], c='r', linewidth=1)

shadow_width = 10

x_fill = np.linspace(0,x_icpt,100)
y_fill = np.linspace(0,shadow_width,100)

ax.fill_between(x_fill, 0, shadow_width, hatch='//////', facecolor='none', edgecolor='none',
                hatchcolor='r')
ax.fill_between(y_fill, 0, y_icpt, hatch='//////', facecolor='none', edgecolor='none',
                hatchcolor='r')

ax_ra = ax.coords['ra']
ax_dec = ax.coords['dec']

ax_ra.set_axislabel("RA (J2000)", size=8)
ax_dec.set_axislabel("Dec (J2000)", size=8)
ax.tick_params(color='w', direction='in', axis='both', labelsize=7, width=0.5)
ax.text(s="Chord Shadow", x=15, y=15, color='r', size=8, fontfamily="serif")

