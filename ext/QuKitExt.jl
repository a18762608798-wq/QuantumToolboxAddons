module QuKitExt
using QuKitCore
import QuantumToolboxAddons: pauli_sum, XXZChain
function pauli_sum(h::XXZChain)
    labels, coeffs = String[], Float64[]
    for j in 1:h.L-1, axis in ("XX","YY","ZZ")
        push!(labels,"I"^(j-1) * axis * "I"^(h.L-j-1))
        push!(coeffs,(isodd(j) ? 1-h.s : h.s) * exp(axis=="ZZ" ? h.delta : -h.delta))
    end
    PauliSum(labels,coeffs)
end
end
