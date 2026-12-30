function dmrg_dense_state(tensors, parameter)
    state = ones(1, 1)
    for A in reverse(tensors)
        left, _, right, _ = size(A)
        rphys = size(state, 2)
        prod = reshape(reshape(A[:, :, :, parameter], left * 2, right) * state, left, 2, rphys)
        state = reshape(permutedims(prod, (1, 3, 2)), left, 2 * rphys)
    end
    return vec(state)
end
