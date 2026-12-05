"""Native resampler."""

import warnings

import dask.array as da
import numpy as np
import xarray as xr

from pyresample.future.geometry import AreaDefinition
from pyresample.resampler import BaseResampler as PRBaseResampler
from pyresample.utils.rasterio import get_area_def_from_raster

from osgeo import gdal_array, gdal, osr

from satpy.resample.base import _update_resampled_coords
from satpy.utils import PerformanceWarning, get_legacy_chunk_size
from satpy.coords import add_crs_xy_coords

from uuid import uuid4

CHUNK_SIZE = get_legacy_chunk_size()


class GDALResampler(PRBaseResampler):
    def resample(self, data, cache_dir=None, mask_area=False, method=gdal.GRA_NearestNeighbour, **kwargs):
        return super().resample(data, cache_dir=cache_dir, mask_area=mask_area, method=method, **kwargs)

    def compute(self, data, method, **kwargs):
        warpped_array = gdalwarp_from_xarray(data, self.target_geo_def, method)
        d_arr = da.from_array(warpped_array, chunks=CHUNK_SIZE)
        new_data = xr.DataArray(d_arr, dims=data.dims)
        return _update_resampled_coords(data, new_data, self.target_geo_def)


def gdalwarp_from_xarray(data: xr.DataArray, target_geo_def: AreaDefinition, method):
    sensor=data.attrs.get("sensor", "")

    gdal.UseExceptions()

    gdal.SetConfigOption("GDAL_GEOLOC_INVERSE_METHOD", "QUADTREE" if "avhrr" in sensor else "BACKMAP")
    gdal.SetConfigOption("GDAL_GEOLOC_USE_MAX_ACCURACY", "YES")
    gdal.SetConfigOption("CHECK_WITH_INVERT_PROJ", "YES")

    data_np = data.values
    swath = data.attrs["area"]
    lons, lats = swath.get_lonlats()
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)

    if data_np.ndim == 2:
        data_np = data_np[np.newaxis, ...]
    if data_np.ndim != 3 or data_np.shape[1:] != lons.shape \
            or lons.shape != lats.shape:
        raise ValueError("Invalid data or geolocation shape")

    geo_path = f"/vsimem/geolocation_{uuid4().hex}.tif"

    with gdal.GetDriverByName("GTiff").Create(
        geo_path,
        lons.shape[1],
        lons.shape[0],
        2,
        gdal.GDT_Float64,
    ) as geo_ds:
        geo_ds.GetRasterBand(1).WriteArray(lons)
        geo_ds.GetRasterBand(2).WriteArray(lats)

    n_bands = data_np.shape[0]
    arr = np.concatenate((data_np, lons[None, ...], lats[None, ...]), axis=0)

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)

    src = gdal_array.OpenArray(arr)
    src.SetMetadata({
                     "SRS": srs.ExportToWkt(),
                     "X_DATASET": geo_path,
                     "Y_DATASET": geo_path,
                     "X_BAND": 1,
                     "Y_BAND": 2,
                     "PIXEL_OFFSET": "0",
                     "LINE_OFFSET": "0",
                     "PIXEL_STEP": "1",
                     "LINE_STEP": "1",
                     "GEOREFERENCING_CONVENTION": "PIXEL_CENTER", }, "GEOLOCATION")

    dst = gdal.Warp(
        "",
        src,
        format="MEM",
        geoloc=True,
        srcBands=list(range(1, src.RasterCount - 1)),
        srcAlpha=False,
        dstSRS=target_geo_def.crs_wkt,
        outputBounds=target_geo_def.area_extent,
        width=target_geo_def.width,
        height=target_geo_def.height,
        targetAlignedPixels=False,
        resampleAlg=method,
        srcNodata=float("nan"),
        dstNodata=float("nan"),
        workingType=gdal.GDT_Float64,
        outputType=gdal.GDT_Float64,
        errorThreshold=0,
        copyMetadata=False,
        transformerOptions=["GEOLOC_USE_TEMP_DATASETS=NO",
                            "GEOLOC_BACKMAP_OVERSAMPLE_FACTOR=2.0",
                            "ALLOW_BALLPARK=NO",
                            "ONLY_BEST=YES",],
        warpOptions=["SRC_COORD_PRECISION=0",
                     "SAMPLE_GRID=YES",
                     "SAMPLE_STEPS=ALL",
                     "SOURCE_EXTRA=16",
                     "UNIFIED_SRC_NODATA=PARTIAL",
                     "OPTIMIZE_SIZE=FALSE",
                     "NUM_THREADS=ALL_CPUS",
                     ],
        warpMemoryLimit=4096,
    )

    return dst.ReadAsArray()

def get_resampler_classes():
    return {"gdal": GDALResampler}
