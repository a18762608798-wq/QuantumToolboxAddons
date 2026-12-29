module QuantumToolboxExt

using LinearAlgebra: Diagonal
import QuKitCore
import QuantumToolbox
import QuantumToolboxAddons

@inline function _fwht!(v::AbstractVector)
    n = length(v)
    h = 1
    while h < n
        step = h << 1
        @inbounds for i in 1:step:n
            for j in i:(i + h - 1)
                a = v[j]
                b = v[j + h]
                v[j] = a + b
                v[j + h] = a - b
            end
        end
        h = step
    end
    return v
end

@inline function _phase_pos_i(::Type{T}, k::Int) where {T<:Complex}
    r = k & 3
    if r == 0
        return one(T)
    elseif r == 1
        return T(im)
    elseif r == 2
        return -one(T)
    else
        return -T(im)
    end
end

@inline function _phase_neg_i(::Type{T}, k::Int) where {T<:Complex}
    r = k & 3
    if r == 0
        return one(T)
    elseif r == 1
        return -T(im)
    elseif r == 2
        return -one(T)
    else
        return T(im)
    end
end

@inline function _space_dims(space)
    if hasproperty(space, :spaces)
        return map(s -> Int(s.size), space.spaces)
    elseif hasproperty(space, :size)
        return (Int(space.size),)
    else
        throw(ArgumentError("unsupported QuantumToolbox space type $(typeof(space))"))
    end
end

function _infer_nqubits(dimensions, mat_dim::Int)
    from_dims = _space_dims(dimensions.from)
    to_dims = _space_dims(dimensions.to)
    from_dims == to_dims || throw(ArgumentError(
        "operator input and output dimensions must match, got $from_dims and $to_dims",
    ))
    prod(from_dims) == mat_dim || throw(DimensionMismatch(
        "operator dimensions $from_dims do not match matrix size ($mat_dim, $mat_dim)",
    ))
    if from_dims == (1,)
        return 0
    elseif all(==(2), from_dims)
        return length(from_dims)
    elseif length(from_dims) == 1 && from_dims[1] > 1 && ispow2(from_dims[1])
        return trailing_zeros(from_dims[1])
    else
        throw(ArgumentError(
            "operator dimensions $from_dims are not compatible with a qubit system (expected all 2s, (1,), or a single power of 2)",
        ))
    end
end

@inline _reverse_bits(mask::UInt64, n::Int) = n == 0 ? UInt64(0) : (bitreverse(mask) >>> (64 - n))

function _validate_max_qubits(max_qubits::Int)
    (0 <= max_qubits <= 62) || throw(ArgumentError(
        "max_qubits must be in 0:62, got $max_qubits",
    ))
    return nothing
end

function _fill_x_slice!(buf::Vector{T}, x::UInt64, terms_x::Vector{Tuple{UInt64,T}}, n::Int) where {T<:Complex}
    dim = 1 << n
    if length(terms_x) > max(n, 4)
        fill!(buf, zero(T))
        @inbounds for (z, c) in terms_x
            buf[Int(z) + 1] += c * _phase_pos_i(T, count_ones(x & z))
        end
        _fwht!(buf)
    else
        k = length(terms_x)
        zvals = Vector{UInt64}(undef, k)
        pcoeffs = Vector{T}(undef, k)
        @inbounds for i in 1:k
            z, c = terms_x[i]
            zvals[i] = z
            pcoeffs[i] = c * _phase_pos_i(T, count_ones(x & z))
        end
        @inbounds for b in 0:(dim - 1)
            bu = UInt64(b)
            acc = zero(T)
            for i in 1:k
                if isodd(count_ones(bu & zvals[i]))
                    acc -= pcoeffs[i]
                else
                    acc += pcoeffs[i]
                end
            end
            buf[b + 1] = acc
        end
    end
    return buf
end

"""
    quantum_object(h::QuKitCore.PauliSum; max_qubits::Int=12)

Convert a `QuKitCore.PauliSum` into a `QuantumToolbox.QuantumObject` operator using
big-endian qubit ordering (qubit `1` is the leftmost Kronecker factor / most
significant bit; qubit `n` is the rightmost factor).

Throws `ArgumentError` if `h.nqubits > max_qubits` to prevent accidental exponential
allocation.
"""
function QuantumToolboxAddons.quantum_object(
    h::QuKitCore.PauliSum{W,C};
    max_qubits::Int=12,
) where {W,C}
    _validate_max_qubits(max_qubits)
    n = h.nqubits
    n <= max_qubits || throw(ArgumentError(
        "PauliSum has $n qubits, exceeding max_qubits=$max_qubits; pass a larger max_qubits explicitly to proceed",
    ))
    T = Complex{real(float(C))}
    dims = n == 0 ? (1,) : ntuple(_ -> 2, n)
    dim = 1 << n

    if isempty(h)
        return QuantumToolbox.Qobj(QuantumToolbox.sparse(Int[], Int[], T[], dim, dim); dims=dims)
    end

    if n == 0
        acc = zero(T)
        for (_, c) in h
            acc += T(c)
        end
        if iszero(acc)
            return QuantumToolbox.Qobj(QuantumToolbox.sparse(Int[], Int[], T[], 1, 1); dims=(1,))
        end
        return QuantumToolbox.Qobj(fill(acc, 1, 1); dims=(1,))
    end

    grouped = Dict{UInt64,Vector{Tuple{UInt64,T}}}()
    for (p, c) in h
        iszero(c) && continue
        x = _reverse_bits(p.xmask[1], n)
        z = _reverse_bits(p.zmask[1], n)
        bucket = get!(grouped, x) do
            Tuple{UInt64,T}[]
        end
        push!(bucket, (z, T(c)))
    end

    if isempty(grouped)
        return QuantumToolbox.Qobj(QuantumToolbox.sparse(Int[], Int[], T[], dim, dim); dims=dims)
    end

    buf = Vector{T}(undef, dim)
    if length(grouped) * 2 >= dim
        mat = zeros(T, dim, dim)
        for (x, terms_x) in grouped
            _fill_x_slice!(buf, x, terms_x, n)
            @inbounds for b in 0:(dim - 1)
                val = buf[b + 1]
                if !iszero(val)
                    mat[Int(UInt64(b) ⊻ x) + 1, b + 1] = val
                end
            end
        end
        return QuantumToolbox.Qobj(mat; dims=dims)
    else
        rows = Int[]
        cols = Int[]
        vals = T[]
        sizehint!(rows, length(grouped) * dim)
        sizehint!(cols, length(grouped) * dim)
        sizehint!(vals, length(grouped) * dim)
        for (x, terms_x) in grouped
            _fill_x_slice!(buf, x, terms_x, n)
            @inbounds for b in 0:(dim - 1)
                val = buf[b + 1]
                if !iszero(val)
                    push!(rows, Int(UInt64(b) ⊻ x) + 1)
                    push!(cols, b + 1)
                    push!(vals, val)
                end
            end
        end
        return QuantumToolbox.Qobj(QuantumToolbox.sparse(rows, cols, vals, dim, dim); dims=dims)
    end
end

"""
    pauli_sum(obj::QuantumToolbox.QuantumObject; atol::Real=1e-12, max_qubits::Int=8)

Decompose a qubit `QuantumToolbox.QuantumObject` operator into a `QuKitCore.PauliSum`
using big-endian qubit ordering (qubit `1` is the leftmost factor). Terms with `abs(coeff) <= atol` are dropped.

Because a general `n`-qubit operator can contain up to `4^n` Pauli terms, `n > max_qubits`
throws `ArgumentError` unless raised explicitly. Uses an in-place per-`xmask` fast
Walsh-Hadamard transform with `O(2^n)` working memory.
"""
function QuantumToolboxAddons.pauli_sum(
    obj::QuantumToolbox.QuantumObject;
    atol::Real=1e-12,
    max_qubits::Int=8,
)
    (isfinite(atol) && atol >= 0) || throw(ArgumentError(
        "atol must be finite and non-negative, got $atol",
    ))
    _validate_max_qubits(max_qubits)
    QuantumToolbox.isoper(obj) || throw(ArgumentError(
        "expected a QuantumToolbox Operator, got $(obj.type)",
    ))
    data = QuantumToolbox.get_data(obj)
    nr, nc = size(data)
    nr == nc || throw(DimensionMismatch(
        "operator matrix must be square, got ($nr, $nc)",
    ))
    n = _infer_nqubits(obj.dimensions, nr)
    n <= max_qubits || throw(ArgumentError(
        "operator has $n qubits, exceeding max_qubits=$max_qubits; pass a larger max_qubits explicitly to proceed",
    ))

    T = Complex{real(float(eltype(data)))}
    if n == 0
        c = T(data[1, 1])
        if abs(c) > atol
            return QuKitCore.PauliSum(0, [QuKitCore.PauliString{0}(0, (), ())], [c])
        end
        return QuKitCore.PauliSum(0, T)
    end

    dim = 1 << n
    inv_dim = inv(real(T)(dim))
    buf = Vector{T}(undef, dim)
    terms = QuKitCore.PauliString{1}[]
    coeffs = T[]

    if QuantumToolbox.issparse(data)
        I, J, V = QuantumToolbox.findnz(data)
        isempty(V) && return QuKitCore.PauliSum(n, T)
        by_x = Dict{UInt64,Vector{Tuple{Int,T}}}()
        @inbounds for k in eachindex(V)
            v = T(V[k])
            iszero(v) && continue
            r = I[k] - 1
            b = J[k] - 1
            x = UInt64(r ⊻ b)
            bucket = get!(by_x, x) do
                Tuple{Int,T}[]
            end
            push!(bucket, (b, v))
        end
        for (x, entries) in by_x
            fill!(buf, zero(T))
            @inbounds for (b, v) in entries
                buf[b + 1] += v
            end
            _fwht!(buf)
            @inbounds for z in 0:(dim - 1)
                zu = UInt64(z)
                c = buf[z + 1] * inv_dim * _phase_neg_i(T, count_ones(x & zu))
                if abs(c) > atol
                    push!(terms, QuKitCore.PauliString{1}(n, (_reverse_bits(x, n),), (_reverse_bits(zu, n),)))
                    push!(coeffs, c)
                end
            end
        end
    elseif data isa Diagonal
        x = UInt64(0)
        any_nz = false
        @inbounds for b in 0:(dim - 1)
            v = T(data.diag[b + 1])
            buf[b + 1] = v
            any_nz |= !iszero(v)
        end
        if any_nz
            _fwht!(buf)
            @inbounds for z in 0:(dim - 1)
                c = buf[z + 1] * inv_dim
                if abs(c) > atol
                    push!(terms, QuKitCore.PauliString{1}(n, (x,), (_reverse_bits(UInt64(z), n),)))
                    push!(coeffs, c)
                end
            end
        end
    else
        for xu in UInt64(0):UInt64(dim - 1)
            any_nz = false
            @inbounds for b in 0:(dim - 1)
                v = T(data[Int(UInt64(b) ⊻ xu) + 1, b + 1])
                buf[b + 1] = v
                any_nz |= !iszero(v)
            end
            any_nz || continue
            _fwht!(buf)
            @inbounds for z in 0:(dim - 1)
                zu = UInt64(z)
                c = buf[z + 1] * inv_dim * _phase_neg_i(T, count_ones(xu & zu))
                if abs(c) > atol
                    push!(terms, QuKitCore.PauliString{1}(n, (_reverse_bits(xu, n),), (_reverse_bits(zu, n),)))
                    push!(coeffs, c)
                end
            end
        end
    end

    return QuKitCore.PauliSum(n, terms, coeffs)
end

end
