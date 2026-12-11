import logging
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import xarray as xr
import zarr

from .convert import convert_matecho_EI, make_attrs_dict

logger = logging.getLogger(__name__)


def mat_to_zarr(
    input: os.PathLike | list[os.PathLike],
    output_dir: os.PathLike | None = None,
    float_dtype: npt.DTypeLike = np.float64,
    to_nan_Sv: float | None = None,
    zarr_format: int = 3,
    range_lims: dict[Any, float] | None = None,
) -> Path:
    """Convert Matecho Echointegration.mat to xarray Zarr format compatible with Echostack

    Parameters
    ----------
    input_paths : PathLike | list[PathLike]
        Paths to the echointegration .mat files.
    output_dir: PathLike, optional
        Output directory in which to save the Zarr store. If None, the parent directory
        of the first input file is used.
    float_dtype : npt.DTypeLike, default=np.float64
        The dtype to use for float. Switch between np.float64 and np.float32 to
        change the store's size on disk.
    to_nan_Sv : float, optional
        An Sv value to mask. Common use is -150 dB for Matecho data.
    zarr_format : int, default 3
        Zarr format.
    range_lims : dict[Any, float], optional
        Mapping of channel labels to maximum depth (e.g. {"120 kHz": 250}), with
        Sv masked below that depth for that channel. Useful when original
        echointegration allowed too much gain noise.

    Returns
    -------
    Path
        Path to the saved Zarr store. Use xr.open_dataset to inspect.
    """

    # Validate inputs
    if isinstance(input, list):  # Normalize to list
        if len(input) == 0:
            raise ValueError("Provide at least one input file.")
        input_lst: list[os.PathLike] = input
    else:
        input_lst: list[os.PathLike] = [input]

    input_paths: list[Path] = [Path(e).expanduser() for e in input_lst]

    for p in input_paths:
        if p.suffix.lower() != ".mat" or not p.is_file():
            raise ValueError(f"Incorrect input file {p}")

    input_paths = [p.resolve() for p in input_paths]

    # Create output_path
    if output_dir is None:
        output_path: Path = input_paths[0].parent / (input_paths[0].stem + ".zarr")
    else:
        output_dirpath: Path = Path(output_dir).expanduser().resolve()
        if not output_dirpath.is_dir():
            raise ValueError("Invalid output_dir (not a directory).")
        output_path: Path = output_dirpath / (input_paths[0].stem + ".zarr")

    # Process files iteratively
    logger.info(f"Processing {len(input_paths)} files → {output_path}")
    for i, filepath in enumerate(input_paths):
        with h5py.File(filepath, "r") as f:
            ds = _process_one_file(f, float_dtype)

        logger.debug("Chunking")
        ds = ds.chunk({"channel": 1, "ping_time": 5000, "depth": 100})

        if range_lims is not None:
            logger.debug("Applying range limits")
            for c, d in range_lims.items():
                var = ds["Sv"]
                ds["Sv"] = var.where(~((var.channel == c) & (var.depth > d)))

        if to_nan_Sv is not None:
            ds["Sv"] = ds["Sv"].where(ds["Sv"] != to_nan_Sv)

        if i == 0:
            logger.info("Saving as Zarr store")
            # First file: create
            ds.to_zarr(output_path, mode="w", zarr_format=zarr_format)
        else:
            logger.info("Appending Zarr store on ping_time dim (aligning chunks)")
            ds.to_zarr(
                output_path,
                mode="a",
                append_dim="ping_time",
                align_chunks=True,
                zarr_format=zarr_format,
            )

    zarr.consolidate_metadata(output_path)

    logger.info("Done with processing!")

    return output_path


def _process_one_file(f: h5py.File, float_dtype: npt.DTypeLike) -> xr.Dataset:
    """Convert a single file"""

    # Build Dataset
    ds = convert_matecho_EI(f, float_dtype)

    # Fetch attributes
    attrs_dict = make_attrs_dict(f)

    # Add attributes
    logger.debug("Appending attributes to variables")
    for var, a in attrs_dict.items():
        if var in ds.variables:
            ds[var].attrs = a

    return ds
