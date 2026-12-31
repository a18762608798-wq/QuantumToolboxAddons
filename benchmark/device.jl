# Run with OPENBLAS_NUM_THREADS=1 julia --project=gpu -t 4 benchmark/device.jl.
# Pass sparse, dense, dense-types or dmrg to select benchmark groups.
# Each workload is timed with explicit CPU and GPU selection.
using CUDA
using LinearAlgebra
using QuantumToolboxAddons
using Random

function compare(f, label)
    timings = map((:cpu, :gpu)) do device
        f(device)
        device === :gpu && CUDA.synchronize()
        minimum(1:3) do _
            1000 * @elapsed begin
                f(device)
                device === :gpu && CUDA.synchronize()
            end
        end
    end
    println(label, ",", join(round.(timings; sigdigits=4), ","))
    flush(stdout)
end

function sparse()
    for L in (10, 12, 14, 16, 18, 20, 22)
        h = XXZChain(L, 0.53)
        spin = spin_sector(L)
        compare("matrix-free,$(length(spin)),NA") do device
            low_energy(h; device, rng=Xoshiro(47))
        end
        sym = symmetry_sector(L; z2=1, refl=1)
        nnz = length(sector_map(h, sym; device=:cpu).nzval)
        compare("CSR,$(length(sym)),$nnz") do device
            low_energy(h, sym; device, rng=Xoshiro(47))
        end
    end
end

function dense(dims=(8, 16, 32, 64, 96, 128, 256), batches=(8, 32, 128, 512), types=(Float64,))
    rng = Xoshiro(202)
    for T in types, N in dims, B in batches
        H = randn(rng, T, N, N, B)
        ops = [randn(rng, T, N, N) for _ in 1:4]
        coeffs = randn(rng, 4, B)
        for vectors in (true, false)
            compare("batched_eigen,$N,$B,$vectors,$T") do device
                batched_eigen(H; device, precision=real(T), vectors)
            end
            compare("batched_ed,$N,$B,$vectors,$T") do device
                batched_ed(ops, coeffs; device, precision=real(T), vectors)
            end
        end
    end
end

function dmrg()
    for (L, chi) in ((6, 8), (12, 8), (12, 16), (16, 16), (16, 32), (24, 32), (32, 32))
        for B in (2, 8, 32)
            params = collect(range(0.21, 0.79; length=B))
            settings = (; chi, sweeps_fp32=1, sweeps_fp64=1, return_tensors=false)
            compare("dmrg,$L,$chi,$B") do device
                batched_dmrg(L, params; device, settings...)
            end
            terms = [(repeat("I", j - 1) * repeat(p, 2) * repeat("I", L - j - 1), c * w)
                     for j in 1:(L - 1) for (p, c) in (("X", exp(2)), ("Y", exp(2)), ("Z", exp(-2)))
                     for w in (isodd(j) ? 0.47 : 0.53,)]
            mpo = pauli_mpo(L, terms)
            compare("MPO DMRG,$L,$chi,$B") do device
                batched_dmrg(fill(mpo, B); device, settings...)
            end
        end
    end
end

CUDA.functional(true)
CUDA.allowscalar(false)
println("Julia threads=$(Threads.nthreads()), BLAS threads=$(BLAS.get_num_threads())")
println("operation,dimensions...,device=:cpu (ms),device=:gpu (ms)")
function dense_types()
    dense((16, 24, 32, 48, 56, 64), (32, 128), (Float32, Float64, ComplexF32, ComplexF64))
end

for (name, run) in (("sparse", sparse), ("dense", dense), ("dmrg", dmrg), ("dense-types", dense_types))
    (isempty(ARGS) || name in ARGS) && run()
end
