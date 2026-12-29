using LinearAlgebra
using QuantumToolboxAddons

# Arguments: device L chi points sweeps_fp32 sweeps_fp64 krylov_dim batch_size
function main(args)
    length(args) <= 8 || throw(ArgumentError("expected at most 8 positional arguments"))
    defaults = ["cpu", "32", "32", "99", "2", "2", "8", "0"]
    defaults[1:length(args)] .= args
    device = Symbol(defaults[1])
    L, chi, points, sweeps_fp32, sweeps_fp64, krylov_dim, chunk = parse.(Int, defaults[2:end])
    points >= 1 || throw(ArgumentError("points must be positive"))
    chunk >= 0 || throw(ArgumentError("batch_size must be nonnegative"))
    if device === :gpu
        @eval using CUDA
        @eval CUDA.allowscalar(false)
    end
    params = points == 1 ? [0.5] : collect(range(0.01, 0.99; length=points))
    batch_size = iszero(chunk) ? nothing : chunk
    settings = (; device, chi, sweeps_fp32, sweeps_fp64, krylov_dim, batch_size,
                return_tensors=false, initial=:dimers, xbias=2.0, zpenalty=0.7)
    return Base.invokelatest(run_benchmark, L, params, settings)
end

function run_benchmark(L, params, settings)
    warmup = merge(settings, (; sweeps_fp32=min(settings.sweeps_fp32, 1),
                                sweeps_fp64=min(settings.sweeps_fp64, 1)))
    batched_dmrg(L, params[1:min(end, 2)]; warmup...)
    measurement = @timed batched_dmrg(L, params; settings...)
    result = measurement.value
    println("device=", settings.device, " L=", L, " chi=", settings.chi,
            " points=", length(params), " BLAS_threads=", BLAS.get_num_threads())
    println("sweeps_fp32=", settings.sweeps_fp32, " sweeps_fp64=", settings.sweeps_fp64,
            " krylov_dim=", settings.krylov_dim, " batch_size=", settings.batch_size)
    println("wall_seconds=", measurement.time, " fp32_seconds=", result.time_fp32,
            " fp64_seconds=", result.time_fp64)
    println("points_per_second=", length(params) / measurement.time)
    println("s,energy")
    for (s, energy) in zip(params, result.energies)
        println(s, ',', energy)
    end
    return nothing
end

main(ARGS)
