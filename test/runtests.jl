using Test

@testset "QuantumToolboxAddons" begin
    include("dmrg.jl")
    include("ed.jl")
    include("symmetry.jl")
    include("density.jl")
    include("excited.jl")
end
