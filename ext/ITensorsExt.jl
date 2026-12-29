module ITensorsExt

import ITensors
import ITensorMPS
import QuantumToolboxAddons

"""
    to_mps(tensors, sites) -> ITensorMPS.MPS

Convert a vector of 3D site tensors arranged along qubits `1:n` with axis layout
`(left, physical, right)` into an `ITensorMPS.MPS` on `sites`.

Qubit `1` (`tensors[1]`, `sites[1]`) corresponds to the most significant (leftmost)
position in big-endian computational basis ordering. Open boundary conditions require
`size(tensors[1], 1) == 1` and `size(tensors[end], 3) == 1`, and adjacent bond
dimensions must match.
"""
function QuantumToolboxAddons.to_mps(
    tensors::AbstractVector{<:AbstractArray{<:Number,3}},
    sites::AbstractVector{<:ITensors.Index},
)
    n = length(tensors)
    n > 0 || throw(ArgumentError("MPS requires at least one site tensor"))
    length(sites) == n || throw(DimensionMismatch(
        "expected $n site indices to match tensors, got $(length(sites))",
    ))

    for i in 1:n
        ITensors.hasqns(sites[i]) && throw(ArgumentError(
            "site index $i carries quantum numbers (QNs); dense tensor conversion requires plain indices",
        ))
        left, phys, right = size(tensors[i])
        phys == ITensors.dim(sites[i]) || throw(DimensionMismatch(
            "tensor $i has physical dimension $phys, expected $(ITensors.dim(sites[i])) for sites[$i]",
        ))
        if i == 1 && left != 1
            throw(DimensionMismatch("first MPS tensor must have left bond dimension 1, got $left"))
        end
        if i == n && right != 1
            throw(DimensionMismatch("last MPS tensor must have right bond dimension 1, got $right"))
        end
        if i < n
            next_left = size(tensors[i + 1], 1)
            right == next_left || throw(DimensionMismatch(
                "bond mismatch between tensor $i (right=$right) and tensor $(i + 1) (left=$next_left)",
            ))
        end
    end

    if n == 1
        data = reshape(Array(tensors[1]), size(tensors[1], 2))
        return ITensorMPS.MPS([ITensors.ITensor(data, sites[1])])
    end

    links = [ITensors.Index(size(tensors[i], 3), "Link,l=$i") for i in 1:(n - 1)]
    mps_tensors = Vector{ITensors.ITensor}(undef, n)
    for i in 1:n
        arr = Array(tensors[i])
        left, phys, right = size(arr)
        if i == 1
            mps_tensors[i] = ITensors.ITensor(reshape(arr, phys, right), sites[1], links[1])
        elseif i == n
            mps_tensors[i] = ITensors.ITensor(reshape(arr, left, phys), links[n - 1], sites[n])
        else
            mps_tensors[i] = ITensors.ITensor(arr, links[i - 1], sites[i], links[i])
        end
    end
    return ITensorMPS.MPS(mps_tensors)
end

end
