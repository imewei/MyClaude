# Detector-frame time series and NeXus-style layouts

Storing and reading stacks of 2D detector frames (SAXS, WAXS, GISAXS, XPCS) as chunked Zarr, and mapping NeXus-style HDF5 layouts onto Zarr groups. General chunk rules, sharding and writing safety are in the parent [SKILL.md](../SKILL.md); HDF5 conversion mechanics in [hdf5.md](hdf5.md); the layout of one XPCS results-file family in [xpcs.md](xpcs.md). The reduction that consumes the frames: [correlation-experimental-data](../../correlation-experimental-data/references/saxs-waxs-gisaxs-reduction.md); the correlators: [correlation-computational-methods](../../correlation-computational-methods/references/xpcs-correlators.md).

The helper below ran (numpy). The Zarr snippets are illustrative: zarr and dask were not installed when this was written; `create_array` takes the arguments shown in [python.md](python.md), and the group calls (`open_group`, `require_group`, `Group.create_array`) and `dask.array.from_zarr` are the standard ones [verify on the installed versions].

## Contents
- What a scan should contain
- NeXus-style layout and how it maps to Zarr
- Chunking a (t, y, x) stack
- Two copies for opposing reads
- Writing during acquisition
- Reading lazily for reduction
- Checks

## What a scan should contain

| Item | Shape | Notes |
|------|-------|-------|
| Raw frames | (n_t, n_y, n_x), integer dtype | counts; keep the detector's invalid-pixel marker |
| Mid-exposure time stamps | (n_t,) float64 s | never assume a uniform rate; dropped frames occur |
| Exposure and frame period | scalars or (n_t,) | |
| Incident-flux monitor and transmission | (n_t,) | per frame, for normalization |
| Pixel mask, flat field, dark | (n_y, n_x) | with an `applied` flag if the detector already used them |
| Geometry | scalars | energy or wavelength, distance, pixel sizes, beam center, rotations; the calibration file's hash |
| Stimulus log | own time base | strain, stress, temperature, torque; separate arrays with their own time axis, plus the interpolation rule |
| Sample and run identifiers | attrs | sample id, spot id, dose per spot |
| Reduced products | I(q,t), σ, two-time maps | stored in a separate group with the reduction parameters |

## NeXus-style layout and how it maps to Zarr

NeXus is a convention on HDF5: groups carry an `NX_class` attribute and fields carry `units`. Typical content (names depend on the writer and version; inspect the file with `scripts/h5_to_zarr.py --inspect` and confirm against the NeXus definition in use):

| NeXus class | Typical path | In Zarr |
|-------------|--------------|---------|
| NXentry | `/entry` | group `entry`, keep `NX_class` and `default` attrs |
| NXinstrument / NXdetector | `/entry/instrument/detector` | `data` (n_t, n_y, n_x) with geometry scalars beside it (`distance`, `x_pixel_size`, `y_pixel_size`, `beam_center_x`, `beam_center_y`, `count_time`, `frame_time`, pixel mask) |
| NXbeam | `/entry/instrument/beam` or `incident_beam` | `incident_energy` or `incident_wavelength` with units |
| NXmonitor | `/entry/monitor` | per-frame counts |
| NXsample | `/entry/sample` | name, temperature and other logs |
| NXdata | `/entry/data` | `signal` and `axes` attributes name the plottable array and its axes; copy the attributes and keep `dimension_names` |
| NXtransformations | geometry chain with `depends_on` | copy attributes verbatim; do not re-derive the geometry |
| NXcanSAS (reduced 1D) | I(Q) with uncertainty | an application definition for reduced small-angle data (the SASdata group holds I, Q, Idev, Qdev); keep a copy for exchange |

Links: Zarr has no HDF5 soft or external links, and `h5_to_zarr.py` does not convert them (see [hdf5.md](hdf5.md)). The EIGER master file links to its numbered data files by external link; convert the data files themselves and carry the master's metadata, and record the mapping in attrs. Carry `units` strings and `NX_class` as attrs (JSON), and list anything dropped.

## Chunking a (t, y, x) stack

Name the dominant read first.

- Frame-wise reads (viewing, per-frame azimuthal integration): chunks span the full frame and few frames.
- Pixel or ROI time series (XPCS correlators, a kinetic trace from a small ROI): chunks span many frames and a small spatial block.
- A mixed pattern: moderate blocks inside shards, but do not expect either pattern to be efficient.

```python
import numpy as np

def chunk_report(shape, chunks, itemsize, shards=None, name=""):
    """Bytes per chunk (uncompressed), frames per chunk, and object counts for a (t, y, x) stack."""
    cb = int(np.prod(chunks)) * itemsize
    unit = shards or chunks
    n_obj = int(np.prod([-(-s // c) for s, c in zip(shape, unit)]))
    print("%-22s chunk %s = %6.1f MiB, %4d frames/chunk, objects %d%s" %
          (name, chunks, cb / 2**20, chunks[0], n_obj, " (shards %s)" % (shards,) if shards else ""))
    return cb, n_obj

shape = (20_000, 2000, 2000)                       # 20k frames of 2000 x 2000 uint16: 160 GB uncompressed
item = 2
print("stack %.0f GB uncompressed; one frame %.1f MiB" % (np.prod(shape) * item / 1e9, 2000 * 2000 * item / 2**20))
a = chunk_report(shape, (4, 2000, 2000), item, name="frame-wise reads")
b = chunk_report(shape, (4096, 64, 64), item, name="ROI time series")
c = chunk_report(shape, (64, 256, 256), item, shards=(512, 1024, 1024), name="balanced, sharded")
d = chunk_report(shape, (1, 2000, 2000), item, name="one frame per chunk")
assert 1 < a[0] / 2**20 < 100 and 1 < b[0] / 2**20 < 100
assert d[1] == 20_000 and c[1] < 3_000
# chunks touched by a 64x64 ROI time series of all 20k frames under each layout
for name, ch in (("frame-wise", (4, 2000, 2000)), ("ROI time series", (4096, 64, 64)), ("balanced", (64, 256, 256))):
    n_chunks = -(-20_000 // ch[0]) * -(-64 // ch[1]) * -(-64 // ch[2])
    print("%-16s ROI(64x64, all frames) reads %5d chunks, %8.1f MiB uncompressed" % (name, n_chunks, n_chunks * np.prod(ch) * item / 2**20))
```

Output: the frame-wise layout makes a 64 × 64 ROI time series read 5000 chunks (160 GB uncompressed, the whole stack), the ROI layout reads 5 chunks (160 MiB), and the balanced layout reads 313 inner chunks (2.5 GiB). A one-frame-per-chunk layout creates 20 000 objects; the sharded layout 160. Compressed sizes are smaller (counts compress well, especially sparse frames); time a representative slice with Blosc + Zstd and bit-shuffle before settling. Counts are integers: never use a lossy codec.

## Two copies for opposing reads

Frame-wise and ROI-wise reads cannot both be efficient on one array. Keep the frames in the layout that the reduction needs (frame-wise or balanced), and write a second, pixel-major copy for the correlators: for each q-bin, the pixel list after the mask, as an array of shape (n_t, n_pix) with long time chunks. That is exactly the `frames` argument of the XPCS correlators.

```python
# illustrative, not run (group calls to verify on the installed zarr 3.x)
import numpy as np
import zarr

root = zarr.open_group("scan_0042.zarr", mode="a")
frames = root["entry/instrument/detector/data"]             # (t, y, x)
rows, cols = roi_pixels                                     # index arrays of the q-bin, after the mask
n_t, n_pix = frames.shape[0], rows.size
roi = root.require_group("derived").create_array("qbin_07", shape=(n_t, n_pix), chunks=(128, n_pix),
                                                  shards=(2048, n_pix), dtype=frames.dtype, overwrite=True)
buf, n_done = [], 0
for t0 in range(0, n_t, 128):                               # read whole frame blocks, keep only the ROI pixels
    buf.append(frames[t0:t0 + 128][:, rows, cols])
    if sum(len(b) for b in buf) >= 2048 or t0 + 128 >= n_t:
        block = np.concatenate(buf); buf = []
        roi[n_done:n_done + len(block)] = block             # whole shards, one writer
        n_done += len(block)
```

One pass over the frame stack can fill all q-bins if the pixel lists are held together; do that instead of re-reading the stack per q-bin. Record the mask, the q-map and the bin edges next to the derived arrays.

## Writing during acquisition

- One writer per chunk or shard; buffer whole time-chunks (for (64, y, x) chunks, 64 frames) before writing, so a chunk is never read-modified-written.
- Reads of unwritten chunks return `fill_value` (0 by default), which looks like zero counts. Record the number of complete frames `n_valid` in an attribute only after the corresponding chunk is written, and have readers cut at `n_valid`. Open-ended acquisitions preallocate a generous shape along time (or resize the array [verify the call on the installed version]).
- Time stamps and monitor arrays are written alongside, with the same index; write them in the same transaction as the frames where the store supports it (Icechunk), otherwise write frames first and the commit marker last.
- Detector invalid-pixel markers (a Dectris EIGER writes 2ⁿ − 1 in masked pixels, for example 4294967295 for 32-bit counts, and a PILATUS writes −1 in module gaps and −2 in bad pixels; from memory, check the detector manual [verify the exact values]): keep them in the raw array, choose `fill_value` deliberately, and apply the mask when reducing, never by overwriting raw data.
- Do not write directly to object storage from the acquisition node unless that path was tested; write locally and copy.

## Reading lazily for reduction

```python
# illustrative, not run
import dask.array as da

frames = da.from_zarr("scan_0042.zarr", component="entry/instrument/detector/data")   # lazy, native chunks
window = frames[1000:1256, 500:1500, 500:1500]                                        # select first, then compute
counts_per_frame = window.sum(axis=(1, 2)).compute()
```

Open lazily, select the frame range or ROI first, then compute, so only the needed chunks are fetched. Reduce frame by frame (a function frame → (q, I, σ) mapped over time chunks with the same geometry and mask), and write the result with the template and region pattern in python.md so every region covers whole chunks. Keep Dask chunks aligned with Zarr chunks or shards. Xarray needs dimension names on the arrays (`dimension_names` in v3), which a plain HDF5 conversion may not provide; set them before using `xr.open_zarr`.

## Checks

- Shape, dtype, chunks, `fill_value`, units and `NX_class` attributes match the plan; the time-stamp array is monotonic and has length n_t.
- Frame sums (counts per frame) of a sample of frames equal the source; the ROI copy equals the same pixels of the frame stack for several random frames.
- Mask and invalid-pixel marker preserved; no frame beyond `n_valid` is read.
- The HDF5 or detector files remain the record until the analysis code has used the store.
