function _validate_device(device)
    (device === :auto || device === :cpu || device === :gpu) ||
        throw(ArgumentError("device must be :auto, :cpu, or :gpu"))
    return nothing
end

# The extension object represents GPU placement; nothing represents CPU placement.
function _cuda_backend(device, extension::Symbol, profitable::Bool)
    _validate_device(device)
    (device === :cpu || (device === :auto && !profitable)) && return nothing
    ext = Base.get_extension(@__MODULE__, extension)
    !isnothing(ext) && ext.is_functional() && return ext
    device === :auto && return nothing
    isnothing(ext) && throw(ArgumentError("load CUDA before selecting device=:gpu"))
    throw(ArgumentError("CUDA is loaded but no functional CUDA device is available"))
end
