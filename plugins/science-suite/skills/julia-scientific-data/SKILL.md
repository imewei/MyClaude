---
name: julia-scientific-data
description: Read, write and process scientific data in Julia with CSV.jl, DataFrames.jl, Arrow.jl, HDF5.jl, Zarr.jl, DSP.jl, FFTW.jl and ARFIMA.jl. Covers format choice, silent type and row problems, chunked and appendable HDF5 or Zarr output, spectra and zero-phase filtering, and simulating and estimating long-memory time series. Use when loading instrument or simulation data, saving results, computing spectra, or analyzing long-range correlation in Julia.
disable-model-invocation: true
---

# Julia Scientific Data

## Expert Agent

- **`julia-pro`**: Julia language and ecosystem specialist.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
  - *Capabilities*: Type-stable I/O pipelines, package selection, performance.

## Format choice

| Data | Format |
|------|--------|
| Text exchange, small tables | CSV |
| Typed tables, shared with Python or R | Arrow |
| N-dimensional arrays with metadata, one file | HDF5 |
| Chunked arrays for object stores or parallel writers | Zarr |

Zarr in Julia (cloud stores, NetCDF and HDF5 migration, dimension order) is covered in [Zarr in Julia](../zarr-cloud-arrays/references/julia.md). Converting HDF5 files to Zarr in bulk is covered in [HDF5 to Zarr](../zarr-cloud-arrays/references/hdf5.md).

The linked Julia page was tested with Zarr.jl 0.11.1. In this environment Zarr 0.10.0 resolved: it has no `Zarr.ZarrS3` submodule, and `zarr_format = 3` warns that v3 support is experimental.

Add the packages you use to your project environment; `Zarr` is usually not in a default one.

## Precision: where values get narrowed or changed

| Operation | What happens | Guard |
|-----------|--------------|-------|
| Write `Float64` into a `Float32` HDF5 dataset or Zarr array | Silently narrowed | Create with `Float64`; assert `eltype` |
| Read `Float32` data from HDF5, Zarr or Arrow | Stays `Float32` | `Float64.(x)` at the boundary |
| Read a `Float32` column written to CSV | Parsed as `Float64` from the short decimal, not the stored binary value | Do not use CSV for exact round trips of `Float32` |
| `fft`, `rfft`, `periodogram` of `Float32` | Single-precision result | Widen before transforming |
| CSV integer too large for `Int64` | Becomes `Float64`, digits lost | Pass `types` with `strict = true` |
| CSV `downcast = true` | Integers shrink, for example to `Int8` | Leave it off |
| `ComplexF64` column through Arrow | Returns as `(re, im)` named tuples | Rebuild with `complex` |

## CSV and DataFrames

`strict = true` turns a value that does not parse into an error. It does not catch rows with too many or too few fields: those only warn, then add columns or fill `missing`. Check the schema yourself.

```julia
using CSV, DataFrames, Statistics

io = IOBuffer("run,temp_K,signal\n1,300.0,0.5\n1,300.0,0.7\n2,310.0,1.1\n")
df = CSV.read(io, DataFrame; strict = true,
              types = Dict(:run => Int64, :temp_K => Float64, :signal => Float64))

@assert names(df) == ["run", "temp_K", "signal"]
@assert !any(ismissing, Matrix(df))
@assert eltype(df.run) == Int64 && eltype(df.signal) == Float64
@assert issorted(df.run)                      # monotonicity check

stats = combine(groupby(df, :run), :signal => mean => :mean_signal, nrow => :n)
@assert stats.mean_signal ≈ [0.6, 1.1] && stats.n == [2, 1]
```

## Arrow

Arrow keeps column types. `DataFrame(Arrow.Table(path))` holds Arrow-backed columns; for an uncompressed file, writing to one throws `ReadOnlyMemoryError`. `copy` the DataFrame to get ordinary vectors.

```julia
using Arrow, DataFrames

path = joinpath(mktempdir(), "run.arrow")
df = DataFrame(t = [0.0, 0.1], n = [1, 2], z = [1.0 + 2.0im, 3.0 - 1.0im])
Arrow.write(path, df; compress = :zstd)

back = copy(DataFrame(Arrow.Table(path)))
back.z = [complex(v.re, v.im) for v in back.z]

@assert eltype(back.t) == Float64 && eltype(back.n) == Int64
@assert eltype(back.z) == ComplexF64
@assert back == df
```

## HDF5

Chunk size is the unit of compression and I/O: match it to the read pattern. `-1` in `max_dims` makes an axis extendable, which needs chunking.

```julia
using HDF5

path = joinpath(mktempdir(), "run.h5")
h5open(path, "w") do f
    d = create_dataset(f, "obs/signal", datatype(Float64),
                       dataspace((4, 0); max_dims = (4, -1));
                       chunk = (4, 16), shuffle = true, deflate = 3)
    for k in 1:3                                  # append one frame at a time
        HDF5.set_extent_dims(d, (4, k))
        d[:, k] = fill(k / 10, 4)
    end
    attributes(d)["units"] = "V"
end

h5open(path, "r") do f
    d = f["obs/signal"]
    last2 = d[:, 2:3]                             # reads only what is indexed
    @assert eltype(d) == Float64 && size(d) == (4, 3)
    @assert last2 == [0.2 0.3; 0.2 0.3; 0.2 0.3; 0.2 0.3]
    @assert read_attribute(d, "units") == "V"
end
```

Julia is column-major, so h5py sees the dimensions reversed: `(4, 3)` here is `(3, 4)` in Python.

## Zarr

Set `fill_value`: without one, reading a chunk that was never written throws. `NaN` also keeps unwritten data distinct from real zeros.

```julia
using Zarr

path = joinpath(mktempdir(), "run.zarr")
z = zcreate(Float64, 4, 0; path, chunks = (4, 16), fill_value = NaN,
            compressor = Zarr.BloscCompressor(cname = "zstd", clevel = 3, shuffle = true),
            attrs = Dict("units" => "V"))
for k in 1:3
    append!(z, fill(k / 10, 4, 1); dims = 2)
end

r = zopen(path)                                   # read-only by default
@assert eltype(r) == Float64 && size(r) == (4, 3)
@assert r[:, 3] == fill(0.3, 4)
@assert r.attrs["units"] == "V"
```

Concurrent writers are safe only when no two touch the same chunk.

## Spectra and filtering (FFTW, DSP)

`rfft` is unnormalized: divide by `N` and double the interior bins to recover amplitudes. Give the sampling rate to `digitalfilter`, and use `filtfilt` for zero phase.

```julia
using FFTW, DSP

fs, N = 1000.0, 2000
t = (0:N-1) ./ fs
x = 1.5 .* sin.(2π * 50 .* t) .+ 0.5 .* sin.(2π * 300 .* t)

amp = 2 .* abs.(rfft(x)) ./ N                     # valid away from DC and Nyquist
f = rfftfreq(N, fs)
k50 = findfirst(==(50.0), f)
@assert eltype(amp) == Float64
@assert isapprox(amp[k50], 1.5; atol = 1e-10)

pxx = welch_pgram(x, 256; fs, window = hanning)
@assert eltype(power(pxx)) == Float64
@assert abs(freq(pxx)[argmax(power(pxx))] - 50) <= fs / 256      # one bin

h = digitalfilter(Lowpass(100.0), Butterworth(4); fs)
y = filtfilt(h, x)
low = 1.5 .* sin.(2π * 50 .* t)
@assert eltype(y) == Float64
@assert maximum(abs, y[200:end-200] .- low[200:end-200]) < 0.01    # edges excluded
```

`FFTW.set_num_threads(n)` and a plan from `plan_rfft(x)` pay off for repeated or large transforms.

## Long-memory time series (ARFIMA)

`arfima(rng, N, σ, d)` simulates fractionally integrated noise with `d` in (-0.5, 0.5); AR coefficients go in an `SVector`. The package only simulates: it has no estimator. The cost grows as `N^2`.

**Do not use the moving-average argument `θ` in ARFIMA.jl 0.4.0.** It writes one element past the end of an array (`BoundsError` under `--check-bounds=yes`, silent memory corruption otherwise), and its sign is opposite to the docstring.

A log-periodogram (GPH) estimate of `d`, checked against a known value:

```julia
using ARFIMA, FFTW, Random, Statistics

function gph(x; power = 0.65)
    N = length(x)
    m = floor(Int, N^power)                       # bandwidth: low frequencies only
    I = abs2.(rfft(x .- mean(x)))[2:m+1] ./ (2π * N)
    r = [-log(4 * sin(π * j / N)^2) for j in 1:m]
    d = cov(r, log.(I)) / var(r)
    return (; d, se = π / sqrt(24m), m)
end

x = arfima(Xoshiro(1), 2^14, 1.0, 0.3)
est = gph(x)

@assert eltype(x) == Float64
@assert abs(est.d - 0.3) < 3 * est.se
```

Report the bandwidth and check that the estimate is stable across `power` values. Short-memory AR terms bias it, and a trend or level shift can imitate long memory.

## Checklist

- [ ] `eltype` checked after every load; `Float32` widened at the boundary
- [ ] Column names, missing values, NaN and monotonicity validated
- [ ] HDF5 and Zarr datasets created as `Float64`, with units in attributes
- [ ] Chunks match the read pattern; `fill_value` set
- [ ] Random seed explicit for simulated series

Tested with CSV 0.10.16, DataFrames 1.8.2, Arrow 2.8.1, HDF5 0.17.3, Zarr 0.10.0, DSP 0.8.4, FFTW 1.10.0 and ARFIMA 0.4.0 on Julia 1.13.5 (environment resolved for 1.12).
