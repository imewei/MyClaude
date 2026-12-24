---
name: julia-model-deployment
disable-model-invocation: true
description: Deploy trained Julia models to production. Covers ONNX model inference (ONNXRunTime.jl), Genie.jl/Oxygen.jl REST API serving, PackageCompiler.jl system images for startup elimination, Docker containerization, and interop with Python serving stacks via PythonCall.jl. Use when deploying Julia ML models or reducing startup latency.
---

# Julia Model Deployment

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

## Expert Agent

For deploying Julia models to production, delegate to:

- **`julia-ml-hpc`**: Julia ML/HPC specialist for ONNX inference, REST serving, PackageCompiler system images, and Python interop.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`

## Model Serialization with JLD2

Save and load trained model parameters:

```julia
using JLD2, Lux, Random

model = Chain(Dense(784, 256, relu), Dense(256, 10))
ps, st = f64(Lux.setup(Random.default_rng(), model))   # Lux initializes in Float32; widen

# Train model...

# Save
jldsave("model.jld2"; ps=ps, st=st)

# Load
saved = load("model.jld2")
ps_loaded = saved["ps"]
st_loaded = saved["st"]
```

## ONNX Inference with ONNXRunTime

Run an existing ONNX model for cross-platform inference:

```julia
using ONNXRunTime

# Load an ONNX model for inference
model = ONNXRunTime.load_inference("model.onnx")

# Run inference. The element type must match the graph's declared input: export with Float64 weights.
# A float32 graph is reduced precision and falls under the rule at the top of this file.
input = Dict(only(model.input_names) => randn(Float64, 1, 784))   # ONNX layout: (batch, features)
output = model(input)
```

Exporting a trained Lux model to ONNX is not covered here: Lux has no direct ONNX exporter, and the General registry has no `ONNXExporter` package. Serve Lux models from the JLD2 `ps`/`st` above, or via Python interop below. To produce an ONNX file, rebuild the architecture as a Flux model, load the trained weights into it, widen it (Flux layers default to Float32), and export it. `ONNXNaiveNASflux` declares graph inputs and outputs as float32 even when the weights are float64, and ONNX Runtime then rejects the file, so rewrite the declarations before saving (0.2.16, internal API):

```julia
using Flux, ONNXNaiveNASflux

flux_model = Chain(Dense(784 => 256, relu), Dense(256 => 10)) |> f64   # then load the trained weights
proto = ONNXNaiveNASflux.modelproto(flux_model)
for io in (proto.graph.input, proto.graph.output)
    # 11 = ONNX TensorProto.DOUBLE
    map!(v -> ONNXNaiveNASflux.ONNX.ValueInfoProto(v.name, size(v), 11), io, io)
end
ONNXNaiveNASflux.save("model.onnx", proto)
```

## Genie.jl REST API

Serve predictions via HTTP:

```julia
using Genie, Genie.Router, Genie.Requests, Genie.Renderer.Json
using JLD2, Lux

# Load model at startup
const MODEL = Chain(Dense(784, 256, relu), Dense(256, 10))
const PARAMS = load("model.jld2")

route("/predict", method=POST) do
    payload = jsonpayload()
    x = Float64.(payload["input"])
    y, _ = MODEL(x, PARAMS["ps"], PARAMS["st"])
    json(Dict("prediction" => Array(y)))
end

route("/health") do
    json(Dict("status" => "healthy", "version" => "1.0.0"))
end

up(8080; async=false)
```

## Oxygen.jl Lightweight Alternative

Minimal API server for simple deployments:

```julia
using Oxygen, HTTP

@post "/predict" function(req::HTTP.Request)
    data = json(req)
    x = Float64.(data["input"])
    y, _ = MODEL(x, PARAMS["ps"], PARAMS["st"])
    return Dict("prediction" => Array(y))
end

@get "/health" function()
    return Dict("status" => "healthy")
end

serve(; host="0.0.0.0", port=8080)
```

## PackageCompiler.jl System Image

Eliminate startup latency with a custom system image:

```julia
using PackageCompiler

# Create sysimage with precompiled packages
create_sysimage(
    [:Lux, :Genie, :JLD2];
    sysimage_path="serving.so",
    precompile_execution_file="precompile_script.jl"
)
```

The precompile script exercises key code paths:

```julia
# precompile_script.jl
using Lux, JLD2, Genie, Random
model = Chain(Dense(10, 5, relu), Dense(5, 2))
ps, st = f64(Lux.setup(Random.default_rng(), model))
x = randn(Float64, 10, 1)
model(x, ps, st)
```

Run with the system image:

```bash
julia --sysimage=serving.so serve.jl
```

### Standalone Application

Build a fully standalone executable:

```julia
create_app(
    ".",                        # Source directory
    "build/serve_app";          # Output directory
    precompile_execution_file="precompile_script.jl"
)
# Do not add force=true by default: it deletes any existing directory at the output path.
# Pass it only after the user has explicitly authorized replacing that directory.
```

## Docker Multi-Stage Build

```dockerfile
# Stage 1: Build sysimage
FROM julia:1.11 AS builder

WORKDIR /app
COPY Project.toml Manifest.toml ./
RUN julia --project=. -e 'using Pkg; Pkg.instantiate()'

COPY . .
RUN julia --project=. -e '
    using PackageCompiler
    create_sysimage(
        [:Lux, :Genie, :JLD2];
        sysimage_path="serving.so",
        precompile_execution_file="precompile_script.jl"
    )'

# Stage 2: Runtime
FROM julia:1.11-slim

WORKDIR /app
COPY --from=builder /app/serving.so .
COPY --from=builder /app/serve.jl .
COPY --from=builder /app/model.jld2 .
# The sysimage still needs the project environment and the package/artifact depot at runtime
COPY --from=builder /app/Project.toml /app/Manifest.toml ./
COPY --from=builder /root/.julia /root/.julia

EXPOSE 8080
HEALTHCHECK CMD curl -f http://localhost:8080/health || exit 1

CMD ["julia", "--project=.", "--sysimage=serving.so", "serve.jl"]
```

Build and run:

```bash
docker build -t julia-model-server .
docker run -p 8080:8080 julia-model-server
```

## Python Interop via PythonCall.jl

Call Julia models from Python serving stacks:

```python
# Python side -- using juliacall
from juliacall import Main as jl

jl.include("load_model.jl")      # Loads model, ps, st
predictions = jl.predict(input_data)
```

Or call Python from Julia:

```julia
using PythonCall

np = pyimport("numpy")
flask = pyimport("flask")

# Bridge Julia inference into a Python web framework
function julia_predict(input_array)
    x = pyconvert(Matrix{Float64}, input_array)
    y, _ = MODEL(x, PARAMS["ps"], PARAMS["st"])
    return Py(Array(y))
end
```

## Latency Optimization

| Strategy | Startup Time | Binary Size | Use Case |
|----------|-------------|-------------|----------|
| Default Julia | ~30s (TTFX) | N/A | Development |
| Sysimage | ~2s | ~500MB | Production servers |
| Standalone app | ~0.5s | ~1GB | Edge / containerized |
| PrecompileTools.jl | ~5s (cached) | N/A | Package development |

## Production Checklist

- [ ] Serialize models with JLD2 (include both `ps` and `st`)
- [ ] Add `/health` endpoint for load balancer probes
- [ ] Build a sysimage to eliminate first-call latency
- [ ] Use multi-stage Docker builds to minimize image size
- [ ] Pin Julia version and `Manifest.toml` for reproducibility
- [ ] Add request validation and error handling middleware
- [ ] Set up structured logging (JSON format for log aggregators)
- [ ] Load test with realistic payloads before deploying
