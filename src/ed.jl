"""Open alternating XXZ chain in the Pauli convention used by batched_dmrg."""
struct XXZChain
    L::Int
    s::Float64
    delta::Float64
    function XXZChain(L::Integer,s::Real;delta::Real=-2)
        2 <= L <= 62 || throw(ArgumentError("expected 2:62 spins"))
        isfinite(Float64(s)) && isfinite(exp(abs(Float64(delta)))) ||
            throw(ArgumentError("nonfinite coupling"))
        new(L,s,delta)
    end
end

# Lin tables. Within each fixed popcount class lowhalf[x+1] is the
# one-based rank; highhalf[y+1] points just before its first admissible x.
struct SpinSector{A,B}
    L::Int
    down::Int
    states::A
    lowhalf::B
    highhalf::B
end
Base.length(s::SpinSector) = length(s.states)

function spin_sector(L::Integer,down::Integer=L÷2; max_states=50_000_000)
    1 <= L <= 40 && 0 <= down <= L || throw(ArgumentError("invalid sector or L > 40"))
    N = binomial(Int(L),Int(down))
    N <= max_states || throw(ArgumentError("sector exceeds max_states"))
    k = L÷2
    groups = [UInt64[] for _ in 0:k]
    lo = Vector{Int}(undef,1<<k)
    for x in 0:length(lo)-1
        g = groups[count_ones(x)+1]
        push!(g,x)
        lo[x+1] = length(g)
    end
    hi = zeros(Int,1<<(L-k))
    states = Vector{UInt64}(undef,N)
    m = 0
    for y in 0:length(hi)-1
        need = down-count_ones(y)
        0 <= need <= k || continue
        hi[y+1] = m
        for x in groups[need+1]
            m += 1
            states[m] = (UInt64(y)<<k) | x
        end
    end
    SpinSector(Int(L),Int(down),states,lo,hi)
end

struct SectorMap{S,T}
    sector::S
    odd::T
    even::T
    xy::T
    zz::T
end
Base.size(a::SectorMap) = (length(a.sector),length(a.sector))

# Conservative crossover on the benchmark workstation. See benchmark/device.jl.
const _AUTO_MATRIX_FREE_MIN_N = 48_000

_ed_backend(device; profitable=false) = _cuda_backend(device, :EDCUDAExt, profitable)

"""
    sector_map(h::XXZChain, s::SpinSector=spin_sector(h.L); device=:auto, precision=Float64)

Build a matrix-free operator on a fixed number-of-down-spins sector. With
`device=:auto`, CUDA is used for large sectors when a functional CUDA extension
is loaded. Use `:cpu` or `:gpu` to select a backend explicitly. A host vector
produces a host result. For repeated GPU products, pass a CUDA vector to
keep the result on the GPU.
"""
function sector_map(h::XXZChain,s::SpinSector=spin_sector(h.L); device=:auto, precision=Float64)
    s.L==h.L || throw(DimensionMismatch("sector width"))
    precision in (Float32,Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device; profitable=length(s) >= _AUTO_MATRIX_FREE_MIN_N)
    s = isnothing(ext) ? _host_sector(s) : ext.upload(s)
    SectorMap(s, precision(1-h.s),precision(h.s),precision(2exp(-h.delta)),precision(exp(h.delta)))
end

_host_sector(s::SpinSector) = s.states isa Vector ? s :
    SpinSector(s.L, s.down, Vector(s.states), Vector(s.lowhalf), Vector(s.highhalf))

@inline function _row_action(i,v,states,lo,hi,L,odd,even,xy,zz)
    k = L÷2
    mask = (UInt64(1)<<k)-1
    @inbounds begin
        word = states[i]
        changed = word ⊻ (word>>1)
        diag = zero(odd)
        value = zero(eltype(v))
        for j in 1:L-1
            w = isodd(j) ? odd : even
            sh = L - 1 - j
            if isodd(changed >> sh)
                target = word ⊻ (UInt64(3) << sh)
                dest = lo[Int(target&mask)+1] + hi[Int(target>>k)+1]
                value += w * v[dest]
                diag -= w
            else
                diag += w
            end
        end
        xy*value + zz*diag*v[i]
    end
end

function (a::SectorMap)(v::Vector)
    s = a.sector
    length(v)==length(s) || throw(DimensionMismatch("sector dimension"))
    out = similar(v,promote_type(eltype(v),typeof(a.xy)))
    args = (s.states,s.lowhalf,s.highhalf,s.L,a.odd,a.even,a.xy,a.zz)
    if length(s) >= 16384 && Threads.nthreads()>1
        Threads.@threads for i in eachindex(v)
            out[i] = _row_action(i,v,args...)
        end
    else
        for i in eachindex(v)
            out[i] = _row_action(i,v,args...)
        end
    end
    out
end
Base.:*(a::SectorMap,v::AbstractVector) = a(v)

"""
    low_energy(h::XXZChain; down=h.L÷2, nev=1, device=:auto, tol=1e-11,
               maxiter=100, rng=Random.default_rng(), max_states=50_000_000)

Compute Krylov low-energy Ritz pairs in a fixed number-of-down-spins sector.
`device=:auto` follows [`sector_map`](@ref). Ritz vectors reside on the selected device.
"""
function low_energy(h::XXZChain;down=h.L÷2, nev=1,device=:auto,tol=1e-11,
                    maxiter=100, rng=Random.default_rng(),max_states=50_000_000)
    s = spin_sector(h.L,down;max_states)
    1 <= nev <= length(s) || throw(ArgumentError("invalid eigenvalue count"))
    a = sector_map(h,s;device)
    return _ed_ritz(a, s, a.sector.states; nev, tol, maxiter, rng)
end

function _ed_start(storage, n, rng)
    v = similar(storage, Float64)
    return copyto!(v, randn(rng, n))
end

function _ed_ritz(a, s, storage; nev, tol, maxiter, rng)
    n = length(s)
    v = _ed_start(storage, n, rng)
    vals,vecs,info = KrylovKit.eigsolve(a, v, nev, :SR; ishermitian=true, tol, maxiter,
                                        krylovdim=min(n, max(30, 2nev+2)))
    info.converged >= nev || error("only $(info.converged) Ritz pairs converged")
    (;energies=vals[1:nev],vectors=vecs[1:nev],residuals=info.normres[1:nev],sector=s)
end

"""Ground energy of -J sum XᵢXᵢ₊₁ - field sum Zᵢ on an open chain."""
function ising_ground_energy(L::Integer;J=1.0,field=1.0)
    L >= 1 || throw(ArgumentError("positive length required"))
    all(isfinite,(J,field)) || throw(ArgumentError("nonfinite parameter"))
    -sum(svdvals(Bidiagonal(fill(Float64(field),L),fill(Float64(J),L-1),:U)))
end
