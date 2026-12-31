using Test

@testset "QuantumToolboxAddons" begin
    include("dmrg.jl")
    include("ed.jl")
    include("symmetry.jl")
    include("density.jl")
    include("excited.jl")
    include("mpo_general.jl")
    include("batched_ed.jl")
    include("device.jl")
end
