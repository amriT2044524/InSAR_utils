import xarray as xr
import h5py
import datetime as dt
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

def process_ifgram_stack(file_path):
    """
    Process an ifgramStack.h5 file into an xarray Dataset, renaming dimensions,
    converting the first column of 'date' to datetime objects, and assigning
    Date, latitude, and longitude coordinates.
    
    Parameters:
    -----------
    file_path : str
        Path to the ifgramStack.h5 file.
        
    Returns:
    --------
    ds : xarray.Dataset
        Processed dataset with renamed dimensions and assigned coordinates.
    """
    def coord_range(df, coord):
        """
        Compute coordinate range for latitude or longitude based on dataset metadata.
        
        Parameters:
        -----------
        df : xarray.Dataset
            Dataset containing metadata attributes (X_FIRST, X_STEP, Y_FIRST, Y_STEP, WIDTH, LENGTH).
        coord : str
            Coordinate type ('lat', 'latitude', 'lon', or 'longitude').
            
        Returns:
        --------
        numpy.ndarray
            Array of coordinate values.
        """
        if coord == 'lat' or coord == 'latitude':
            latrange = np.linspace(
                float(df.attrs['Y_FIRST']),
                float(df.attrs['Y_FIRST']) + float(df.attrs['Y_STEP']) * float(df.attrs['LENGTH']),
                int(df.attrs['LENGTH'])
            )
            return latrange
        elif coord == 'lon' or coord == 'longitude':
            lonrange = np.linspace(
                float(df.attrs['X_FIRST']),
                float(df.attrs['X_FIRST']) + float(df.attrs['X_STEP']) * float(df.attrs['WIDTH']),
                int(df.attrs['WIDTH'])
            )
            return lonrange
        else:
            raise ValueError("coord must be 'lat', 'latitude', 'lon', or 'longitude'")

    # Open the dataset
    ds = xr.open_dataset(file_path, engine='h5netcdf', phony_dims='sort', decode_coords="all")

    # Rename dimensions
    ds = ds.rename_dims({
        'phony_dim_0': 'Date',
        'phony_dim_1': 'latitude',
        'phony_dim_2': 'longitude'
    })

    # Extract the first column of the 'date' variable
    first_date = ds['date'].values[:, 0]
    last_date = ds['date'].values[:, 1]

    # Convert byte strings to datetime objects
    date_t1 = [datetime.strptime(date.decode('utf-8'), '%Y%m%d') for date in first_date]
    date_t2 = [datetime.strptime(date.decode('utf-8'), '%Y%m%d') for date in last_date]

    # Assign coordinates
    ds = ds.assign_coords({
        'Date': ('Date', np.array(date_t1)),
        'latitude': ('latitude', coord_range(ds, 'latitude')),
        'longitude': ('longitude', coord_range(ds, 'longitude'))
    })

    return ds,date_t1,date_t2

# df_ifgramStack,t1,t2 = process_ifgram_stack(file_path)
# df_ifgramStack.to_netcdf('ifgramStack_processed.nc')

# lon_value = 81.918404
# lat_value = 30.284602

# plt.figure(figsize=(10, 3))
# subset['coherence'].plot(marker='o', linestyle=':')  # Dotted line
# plt.title(f'Coherence for lon={lon_value}, lat={lat_value}')
# plt.xlabel('Date')
# plt.ylabel('Coherence')
# plt.show()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mintpy.utils import ptime, readfile, utils as ut


def plot_displacement_points_single_ts_matplotlib(
    my_lat,
    my_lon,
    ts_file,
    proj_dir,
    to_cm=True,
    center_first_epoch=True,
    figsize=(7, 3.5),
    out_csv_dir=None,
    figure_path=None,
    key_words="mintpy_displacement",
    title=None,
    text_color="#505050",
    show_legend=True,
    ref_lines_cm=(3, 10),
    rate_guides_cm_per_year=None,
    xrot=0,
    point_style="both"
):
    """
    Plot MintPy time series for multiple (lat, lon) points.

    point_style : 'both' (line+filled), 'line', or 'points' (hollow, unique color)
    """

    ts_path = ts_file if os.path.isabs(ts_file) else os.path.join(proj_dir, ts_file)
    all_rows = []

    for lat, lon in zip(my_lat, my_lon):
        dates, dis, dis_std = ut.read_timeseries_lalo(lat=lat, lon=lon, ts_file=ts_path)
        arr = np.asarray(dis).squeeze()
        if arr.ndim != 1 or arr.size == 0:
            print(f"⚠️  Skipping ({lat:.6f}, {lon:.6f}) — invalid array.")
            continue

        if center_first_epoch:
            arr = arr - arr[0]
        if to_cm:
            arr = arr * 100.0

        df_i = pd.DataFrame({
            "Date": pd.to_datetime(dates),
            "Displacement": arr,
            "Point": f"Lat:{lat:.5f}, Lon:{lon:.5f}"
        })
        all_rows.append(df_i)

    if not all_rows:
        raise ValueError("No valid time series extracted.")
    df = pd.concat(all_rows, ignore_index=True)

    unique_points = df["Point"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_points)))
    color_map = dict(zip(unique_points, colors))

    fig, ax = plt.subplots(figsize=figsize)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))   # <-- month format

    for key, grp in df.groupby("Point", sort=False):
        c = color_map[key]
        if point_style == "line":
            ax.plot(grp["Date"], grp["Displacement"], lw=1.0, color=c, label=key)
        elif point_style == "points":
            ax.plot(grp["Date"], grp["Displacement"],
                    marker="o", markersize=4, linestyle="None",
                    markerfacecolor='none', markeredgecolor=c, label=key)
        else:
            ax.plot(grp["Date"], grp["Displacement"],
                    marker="o", ms=3, lw=0.8, color=c, label=key)

    # Reference lines
    if ref_lines_cm:
        for ycm in ref_lines_cm:
            ax.axhline(y=ycm, color="k", lw=0.8, ls="--", alpha=0.5)
            ax.text(df["Date"].min(), ycm, f" {ycm:.0f} cm",
                    va="bottom", ha="left", fontsize=9, color="k", alpha=0.7)

    # Rate guides
    if rate_guides_cm_per_year:
        tmin, tmax = df["Date"].min(), df["Date"].max()
        tvec = pd.date_range(tmin, tmax, periods=200)
        years = (tvec - tmin).days / 365.25
        for r in rate_guides_cm_per_year:
            ax.plot(tvec, r * years, ls=":", color="k", alpha=0.5,
                    label=f"{r:g} cm/yr")

    ax.set_ylabel("LOS Displacement [cm]" if to_cm else "LOS Displacement [m]", color=text_color)
    if title:
        ax.set_title(title, color=text_color)
    plt.setp(ax.get_xticklabels(), rotation=xrot, ha="right")
    if show_legend:
        ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if figure_path:
        os.makedirs(figure_path, exist_ok=True)
        fig.savefig(os.path.join(figure_path, f"{key_words}_multipoint.png"),
                    dpi=300, bbox_inches="tight")
        print(f"✅ Figure saved: {key_words}_multipoint.png")

    return fig, ax, df

# lats = [30.286530,30.284556,30.285279,30.282446, 30.285978]
# lons = [81.917250,81.920619,81.914713,81.922008, 81.918706]

# ts_file='timeseries_2017_2024_h_125_63_False_P_RG_False.h5'

# proj_dir = mint_path

# fig, ax, df_long = plot_displacement_points_single_ts_matplotlib(
#     my_lat=lats,
#     my_lon=lons,
#     ts_file=ts_file,
#     proj_dir=proj_dir,
#     key_words=f"Humla",
#     show_legend=True,
#     ref_lines_cm=(0),
#     point_style='points',
#     # figure_path="../figures_output",
#     # out_csv_dir="./csv",
#     title=f"a) long term seasonal Displacement",
#     figsize=(7, 2.2),

# )
# plt.show()


