"""Native resampler."""

import warnings
from math import lcm  # type: ignore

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

CHUNK_SIZE = get_legacy_chunk_size()

gdal.UseExceptions()




class GDALResampler(PRBaseResampler):
    def __init__(self, method=gdal.GRA_NearestNeighbour):
        self.method = method
        super().__init__()

    def resample(self, data, cache_dir=None, mask_area=False, **kwargs):
        return super().resample(data, cache_dir=cache_dir, mask_area=mask_area, **kwargs)

    def compute(self, data, **kwargs):
        warpped_array = gdalwarp_from_xarray(data, self.target_geo_def, self.method)
        d_arr = da.from_array(warpped_array, chunks=CHUNK_SIZE)
        new_data = xr.DataArray(d_arr, dims=data.dims)
        return _update_resampled_coords(data, new_data, self.target_geo_def)


def _ensure_dask_array(d_arr):
    if not isinstance(d_arr, da.Array):
        d_arr = da.from_array(d_arr, chunks=CHUNK_SIZE)
    return d_arr

def gdalwarp_from_xarray(data: xr.DataArray, target_geo_def: AreaDefinition, method):
    gdal.SetConfigOption("GDAL_GEOLOC_INVERSE_METHOD", "BACKMAP")
    gdal.SetConfigOption("GDAL_GEOLOC_USE_MAX_ACCURACY", "YES")
    gdal.SetConfigOption("CHECK_WITH_INVERT_PROJ", "YES")

    data_np = data.values
    swath = data.attrs["area"]
    lon, lat = swath.get_lonlats()
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)

    if data_np.ndim == 2:
        data_np = data_np[np.newaxis, ...]
    if data_np.ndim != 3 or data_np.shape[1:] != lon.shape \
            or lon.shape != lat.shape:
        raise ValueError("Invalid data or geolocation shape")
    n_bands = data_np.shape[0]
    arr = np.concatenate((data_np, lon[None, ...], lat[None, ...]), axis=0)

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)

    src = gdal_array.OpenArray(arr)
    src.SetMetadata({"SRS": srs.ExportToWkt(),
                     "X_BAND": str(n_bands + 1),
                     "Y_BAND": str(n_bands + 2),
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
        resampleAlg=gdal.GRA_Lanczos,
        srcNodata=float("nan"),
        dstNodata=float("nan"),
        workingType=gdal.GDT_Float64,
        outputType=gdal.GDT_Float64,
        errorThreshold=0,
        copyMetadata=False,
        transformerOptions=["GEOLOC_USE_TEMP_DATASETS=NO",
                            "GEOLOC_BACKMAP_OVERSAMPLE_FACTOR=2.0",
                            "ALLOW_BALLPARK=NO",
                            "ONLY_BEST=YES", ],
        warpOptions=["SRC_COORD_PRECISION=0",
                     "SAMPLE_GRID=YES",
                     "SAMPLE_STEPS=ALL",
                     "SOURCE_EXTRA=8",
                     "UNIFIED_SRC_NODATA=PARTIAL",
                     "OPTIMIZE_SIZE=FALSE", ],
        warpMemoryLimit=4096,)

    return dst.ReadAsArray()

    # area = get_area_def_from_raster(dst,
    #                                 area_id=target_geo_def.area_id,
    #                                 name=target_geo_def.description,
    #                                 proj_id=target_geo_def.proj_id)
    # coords = {key: value for key, value in data.coords.items() if key not in ("x", "y", "crs")
    #           and not {"x", "y"}.intersection(value.dims)}
    # result = xr.DataArray(
    #     data=da.from_array(dst.ReadAsArray(), chunks="auto"),
    #     dims=data.dims,
    #     coords=coords,
    #     attrs=data.attrs.copy(),
    #     name=data.name,
    # )


def get_resampler_classes():
    return {"gdal": GDALResampler}
