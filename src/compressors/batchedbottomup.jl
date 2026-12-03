import H2Trees: levels, LevelIterator

"""
    CrossFit

Fit of [`BatchedBottomUp`](@ref) that expresses the rows of a block `S` by its pivot rows
`I` exactly on the pivot columns `J`: `U = S[:, J] * inv(S[I, J])`. A leaf basis is `U`,
the transfer matrices of a cluster are the row blocks of its children in `U`.
"""
struct CrossFit end

"""
    LeastSquaresFit

Fit of [`BatchedBottomUp`](@ref) that expresses the rows of a block `S` by its pivot rows
`I` in the least-squares sense over all sampled columns: `U = S * pinv(S[I, :])`, with
`U[I, :]` the identity as for [`CrossFit`](@ref). Requires a `FullPivotingACA`; after its
`LeaveOneOutEstimator` the fit reuses the estimator's orthonormal basis of the pivot rows.
Supported on the CPU for `FarData`.
"""
struct LeastSquaresFit end

"""
    BatchedBottomUp{SelectorType,CompressorType,FitType}

Compressor that constructs the nested bases from the leaves to the root and evaluates
the matrix entries of a whole level in one batch.

The construction has three phases:

 1. The far-field pivots of every cluster are selected from the geometry alone, without
    matrix entries.
 2. For each cluster of a level one dense block against its far-field pivots is evaluated.
    Its other indices are all points of a leaf, or the pivots of the children.
 3. The pivots of the cluster are selected in this block, and its basis or transfer
    matrices are fitted to it.

# Fields

  - `selector::SelectorType`: geometric pivoting strategy for the first phase,
    e.g. `AdaptiveCrossApproximation.TreeMimicryPivoting`
  - `compressor::CompressorType`: factorization of a dense block for the third phase, e.g.
    a `FullPivotingACA`
  - `fit::FitType`: how the basis or transfer matrices are fitted to the block in the
    third phase, e.g. [`CrossFit`](@ref)

# Notes

The batched evaluation leaves the choice between CPU and GPU to the kernel matrix.
Directional H²-matrices require [`BottomUp`](@ref).
"""
mutable struct BatchedBottomUp{SelectorType,CompressorType,FitType}
    selector::SelectorType
    compressor::CompressorType
    fit::FitType

    function BatchedBottomUp(selector, compressor, fit=CrossFit())
        return new{typeof(selector),typeof(compressor),typeof(fit)}(
            selector, compressor, fit
        )
    end
end

"""
    BatchedBottomUp(; selector, compressor, fit=CrossFit())

Build a [`BatchedBottomUp`](@ref) compressor from keyword arguments.

# Keyword Arguments

  - `selector`: geometric pivoting strategy that selects the far-field pivots
  - `compressor`: factorization of a dense block
  - `fit`: fit of the basis or transfer matrices to the block
"""
function BatchedBottomUp(; selector, compressor, fit=CrossFit())
    return BatchedBottomUp(selector, compressor, fit)
end

# Phase 1 for one node: up to `maxrank` eligible points out of the far nodes
# `idcs`. A geometric filter may return 0 once all eligible candidates are used.
# `functor` is a pivoting functor of `selector` for `maxrank` pivots that is reset and
# reused (see `_reusablefunctor`), or `nothing` to build a new one.
function _selectfarpivots(
    selector, refidcs::Vector{Int}, idcs::Vector{Int}, fartree, maxrank::Int,
    functor=nothing,
)
    limit = min(maxrank, length(refidcs))
    n = 0
    for node in idcs
        n += _clustersize(fartree, node, limit - n)
        n == limit && break
    end
    n == 0 && return Int[]

    if isnothing(functor)
        functor = selector(refidcs, idcs, n)
    else
        AdaptiveCrossApproximation.reset!(functor, refidcs, idcs)
    end
    pivots = Vector{Int}(undef, n)
    for npivot in 1:n
        pivot = npivot == 1 ? functor() : functor(npivot)
        if iszero(pivot)
            resize!(pivots, npivot - 1)
            break
        end
        pivots[npivot] = pivot
    end
    return pivots
end

# Pivoting functor of `selector` for up to `maxrank` pivots that `_selectfarpivots` can
# reset and reuse for every node of one task, or `nothing` to build one per node.
_reusablefunctor(selector, maxrank::Int) = nothing
_reusablefunctor(selector::TreeMimicryPivoting, maxrank::Int) = selector(Int[], Int[], maxrank)

# Opt-in per-level stage timing (assemble vs. compress), matching the
# `ACA_GPU_TIMING` convention on the assembly side. Enable with
# `NCA_BATCHED_TIMING=1` to isolate the ACA+basis/transfer share against the
# block-assembly share, on either the CPU or GPU backend.
_batched_timing() = get(ENV, "NCA_BATCHED_TIMING", "0") == "1"

# ---------------------------------------------------------------------------
# Backend seams (Phase 2 + Phase 3). `testbases`/`trialbases` build the level
# metadata (Phase 1 book-keeping) and then call these two hooks; the CPU
# methods below hold the original code verbatim, while a GPU `farmatrix`
# supplies its own methods (NestedCrossApproximationCUDAExt) that keep the whole
# level resident on the device. `assemble_level` returns an opaque `storage`
# whose type selects which `compresslevel_*!` method runs, so the leaf->root
# traversal skeleton stays backend-agnostic and unduplicated.
# ---------------------------------------------------------------------------

"""
    assemble_level(farmatrix, rowidcs, colidcs; maxrank, ntasks, transposed=false) -> storage

Phase 2: assemble one tree level's dense far blocks (block `i` is
`rowidcs[i] × colidcs[i]`). The CPU method returns a plain `Vector{Matrix}`;
the returned storage type is the backend seam consumed by `compresslevel_*!`.
`maxrank` is unused here on CPU (blocks are exactly sized) but sets the padded
buffer width for the GPU method.
With `transposed=true`, evaluates `transpose(farmatrix[colidcs[i], rowidcs[i]])`
into the same layout, for trial-side compression without conjugation.
"""
function assemble_level(
    farmatrix::AbstractKernelMatrix{T},
    rowidcs::AbstractVector{<:AbstractVector{Int}},
    colidcs::AbstractVector{<:AbstractVector{Int}};
    maxrank::Int,
    ntasks::Integer=1,
    transposed::Bool=false,
) where {T}
    blocks = [
        _newblock(farmatrix, length(rowidcs[i]), length(colidcs[i])) for i in eachindex(rowidcs)
    ]
    if transposed
        assemble_blocks(farmatrix, transpose.(blocks), colidcs, rowidcs; ntasks=ntasks)
    else
        assemble_blocks(farmatrix, blocks, rowidcs, colidcs; ntasks=ntasks)
    end
    return blocks
end

# Other dense compressors keep their original interface; full-pivoted ACA
# rescales its sampled residual in the large-far-field limit and hands the global
# row and column indices of the block and the column weights of the far pivots, e.g.
# for `WeightedFNormEstimator`, to its convergence criterion before it starts.
_compressblock(cfg, block, maxrank, rowidcs=nothing, colidcs=nothing, colweights=nothing) =
    cfg(block, maxrank)
function _compressblock(
    cfg::FullPivotingACA,
    block,
    maxrank,
    rowidcs=axes(block, 1),
    colidcs=axes(block, 2),
    colweights=nothing,
)
    return cfg(block, maxrank; sampled=true, rowidcs, colidcs, colweights)
end

# Whether the criterion of the compressor uses the stratified weights of the far pivots
# (`AdaptiveCrossApproximation.stratifiedweights`); supported with `DirectionalData`.
function _useweights(compressor)
    cfg = compressor.compressor
    return cfg isa FullPivotingACA &&
           AdaptiveCrossApproximation.usescolumnweights(cfg.convergence)
end

# Stratified weights of the far pivots `pivots` just selected by `functor`.
function _farweights(functor, pivots)
    functor isa AdaptiveCrossApproximation.TreeMimicryPivotingFunctor || throw(
        ArgumentError("stratified column weights require TreeMimicryPivoting")
    )
    return AdaptiveCrossApproximation.stratifiedweights(functor, length(pivots))
end

_blockweights(::Nothing, i) = nothing
_blockweights(blockweights, i) = blockweights[i]

# The cross fit is the default level step, on the CPU below and on the GPU in the CUDA
# extension; other fits add their own methods. `args` are the 12 arguments after `cfg`.
compresslevel_test!(::CrossFit, cfg, args::Vararg{Any,12}; kwargs...) =
    compresslevel_test!(cfg, args...; kwargs...)
compresslevel_trial!(::CrossFit, cfg, args::Vararg{Any,12}; kwargs...) =
    compresslevel_trial!(cfg, args...; kwargs...)

function compresslevel_test!(fit, cfg, storage, args::Vararg{Any,11}; kwargs...)
    return throw(
        ArgumentError(
            "compresslevel_test! is not implemented for $(typeof(fit)), $(typeof(cfg)) " *
            "and $(typeof(storage)).",
        ),
    )
end

function compresslevel_trial!(fit, cfg, storage, args::Vararg{Any,11}; kwargs...)
    return throw(
        ArgumentError(
            "compresslevel_trial! is not implemented for $(typeof(fit)), $(typeof(cfg)) " *
            "and $(typeof(storage)).",
        ),
    )
end

"""
    compresslevel_test!(cfg, storage, subtree, activeclusters, tvalues,
                        blockpivots, childranges, nodechildren, tpivots, bases,
                        transfer, maxrank, pbar; scheduler)

Phase 3 (test side): for each active cluster select its own pivots via the ACA
callable `cfg`, then build its leaf basis (`nestedtestbasis`) or child transfer
matrices (`testtransfer`) from the assembled block. Writes `tpivots`, `bases`,
`transfer` by global node id. Dispatched on `storage` (host `Vector{Matrix}`
here); the GPU method batches the same steps over a device stack.
Full-pivoted ACA rescales the squared sampled residual by `s/(s-r)` without
counting the full far-field columns. The global indices of a block's rows and sampled
columns, `tvalues[i]` and `blockpivots[i]`, reach its convergence criterion.

The per-cluster loop runs under `scheduler` (`@tasks`), since each iteration
compresses an independent block and writes a distinct node id — the only shared
mutable state is the ACA scratch buffer, which is task-local (`@local`). The GPU
method ignores `scheduler` (a whole level is one batched launch).
"""
function compresslevel_test!(
    cfg,
    storage::AbstractVector{<:AbstractMatrix{T}},
    subtree,
    activeclusters,
    tvalues,
    blockpivots,
    childranges,
    nodechildren,
    tpivots,
    bases,
    transfer,
    maxrank::Int,
    pbar;
    scheduler=SerialScheduler(),
) where {T}
    maxrows = maximum(length, tvalues)
    maxcols = maximum(size(b, 2) for b in storage)
    @tasks for i in eachindex(activeclusters)
        @set scheduler = scheduler
        @local scratch = Matrix{T}(undef, maxrows, maxcols)

        t = activeclusters[i]
        m, n = size(storage[i])
        Ascratch = view(scratch, 1:m, 1:n)
        copyto!(Ascratch, storage[i])
        _, rowpivots, colpivots = _compressblock(
            cfg, Ascratch, maxrank, tvalues[i], blockpivots[i]
        )

        tpivots[t] = tvalues[i][rowpivots]
        localbuffer = storage[i][:, colpivots]

        if isleaf(subtree, t)
            bases[t] = nestedtestbasis(collect(1:m), rowpivots, localbuffer)
        else
            children = nodechildren[i]
            nodetransfers = Vector{Matrix{T}}(undef, length(children))
            for j in eachindex(children)
                nodetransfers[j] = testtransfer(rowpivots, childranges[i][j], localbuffer)
            end
            transfer[t] = nodetransfers
        end
        next!(pbar)
    end
    return nothing
end

"""
    compresslevel_trial!(cfg, storage, subtree, activeclusters, svalues,
                         blockpivots, childranges, nodechildren, spivots, bases,
                         transfer, maxrank, pbar)

Phase 3 (trial side): mirrors [`compresslevel_test!`], but
`nestedtrialbasis`/`trialtransfer` expect a buffer shaped
(far-pivot-rank × own-trial-dofs), the transpose of the block's own
orientation, so the local slice is transposed before use. `transpose`, not
adjoint: `T` is typically complex (BEM) and adjoint would wrongly conjugate.
"""
function compresslevel_trial!(
    cfg,
    storage::AbstractVector{<:AbstractMatrix{T}},
    subtree,
    activeclusters,
    svalues,
    blockpivots,
    childranges,
    nodechildren,
    spivots,
    bases,
    transfer,
    maxrank::Int,
    pbar;
    scheduler=SerialScheduler(),
) where {T}
    maxrows = maximum(length, svalues)
    maxcols = maximum(size(b, 2) for b in storage)
    @tasks for i in eachindex(activeclusters)
        @set scheduler = scheduler
        @local scratch = Matrix{T}(undef, maxrows, maxcols)

        s = activeclusters[i]
        m, n = size(storage[i])
        Ascratch = view(scratch, 1:m, 1:n)
        copyto!(Ascratch, storage[i])
        _, rowpivots, colpivots = _compressblock(
            cfg, Ascratch, maxrank, svalues[i], blockpivots[i]
        )

        spivots[s] = svalues[i][rowpivots]
        localbuffer = Matrix(transpose(storage[i][:, colpivots]))

        if isleaf(subtree, s)
            bases[s] = nestedtrialbasis(collect(1:m), rowpivots, localbuffer)
        else
            children = nodechildren[i]
            nodetransfers = Vector{Matrix{T}}(undef, length(children))
            for j in eachindex(children)
                nodetransfers[j] = trialtransfer(rowpivots, childranges[i][j], localbuffer)
            end
            transfer[s] = nodetransfers
        end
        next!(pbar)
    end
    return nothing
end

"""
    compresslevel_test!(::LeastSquaresFit, cfg, storage, subtree, activeclusters, tvalues,
                        blockpivots, childranges, nodechildren, tpivots, bases,
                        transfer, maxrank, pbar; scheduler)

Phase 3 (test side) with [`LeastSquaresFit`](@ref): as for the cross fit, but the fully
pivoted ACA `cfg` is built once per task and runs in place on the assembled block, from
which [`leastsquaresbasis`](@ref) fits the rows to all sampled columns. A leaf basis is
this basis, the transfer matrices are the row blocks of the children in it.
"""
function compresslevel_test!(
    ::LeastSquaresFit,
    cfg::FullPivotingACA,
    storage::AbstractVector{<:AbstractMatrix{T}},
    subtree,
    activeclusters,
    tvalues,
    blockpivots,
    childranges,
    nodechildren,
    tpivots,
    bases,
    transfer,
    maxrank::Int,
    pbar;
    scheduler=SerialScheduler(),
) where {T}
    maxrows = maximum(length, tvalues)
    maxcols = maximum(size(b, 2) for b in storage)
    # The leave-one-out criterion holds its own pivot-row basis and R Q.
    r = if cfg.convergence isa AdaptiveCrossApproximation.LeaveOneOutEstimator
        0
    else
        min(maxrows, maxcols)
    end
    @tasks for i in eachindex(activeclusters)
        @set scheduler = scheduler
        @local begin
            compressor = cfg(storage[1], maxrows, maxcols, maxrank)
            # Pivot-row basis and R Q unless the criterion holds them.
            Q, Rq, Z = zeros(T, maxcols, r), zeros(T, r, r), zeros(T, maxrows, r)
        end

        t = activeclusters[i]
        A = storage[i]
        m, n = size(A)
        rank, rowpivots, _ = _compressblock(
            compressor, A, maxrank, tvalues[i], blockpivots[i]
        )
        tpivots[t] = tvalues[i][rowpivots]

        permutation = compressor.pivoting.rowpivots
        convcrit = compressor.convergence
        basis = if convcrit isa AdaptiveCrossApproximation.LeaveOneOutEstimatorFunctor
            leastsquaresbasis(
                A,
                permutation,
                rank,
                view(convcrit.Q, 1:n, :),
                convcrit.Rq,
                view(convcrit.Z, 1:m, :),
                convcrit.checkedrank,
                convcrit.zrank,
            )
        else
            leastsquaresbasis(
                A, permutation, rank, view(Q, 1:n, :), Rq, view(Z, 1:m, :), 0, 0
            )
        end

        if isleaf(subtree, t)
            bases[t] = basis
        else
            children = nodechildren[i]
            nodetransfers = Vector{Matrix{T}}(undef, length(children))
            for j in eachindex(children)
                nodetransfers[j] = basis[childranges[i][j], :]
            end
            transfer[t] = nodetransfers
        end
        next!(pbar)
    end
    return nothing
end

"""
    compresslevel_trial!(::LeastSquaresFit, cfg, storage, subtree, activeclusters, svalues,
                         blockpivots, childranges, nodechildren, spivots, bases,
                         transfer, maxrank, pbar; scheduler)

Phase 3 (trial side) with [`LeastSquaresFit`](@ref): mirrors the test side; bases and
transfer matrices are the transposes (not adjoints) of the fitted basis and its rows.
"""
function compresslevel_trial!(
    ::LeastSquaresFit,
    cfg::FullPivotingACA,
    storage::AbstractVector{<:AbstractMatrix{T}},
    subtree,
    activeclusters,
    svalues,
    blockpivots,
    childranges,
    nodechildren,
    spivots,
    bases,
    transfer,
    maxrank::Int,
    pbar;
    scheduler=SerialScheduler(),
) where {T}
    maxrows = maximum(length, svalues)
    maxcols = maximum(size(b, 2) for b in storage)
    # The leave-one-out criterion holds its own pivot-row basis and R Q.
    r = if cfg.convergence isa AdaptiveCrossApproximation.LeaveOneOutEstimator
        0
    else
        min(maxrows, maxcols)
    end
    @tasks for i in eachindex(activeclusters)
        @set scheduler = scheduler
        @local begin
            compressor = cfg(storage[1], maxrows, maxcols, maxrank)
            # Pivot-row basis and R Q unless the criterion holds them.
            Q, Rq, Z = zeros(T, maxcols, r), zeros(T, r, r), zeros(T, maxrows, r)
        end

        s = activeclusters[i]
        A = storage[i]
        m, n = size(A)
        rank, rowpivots, _ = _compressblock(
            compressor, A, maxrank, svalues[i], blockpivots[i]
        )
        spivots[s] = svalues[i][rowpivots]

        permutation = compressor.pivoting.rowpivots
        convcrit = compressor.convergence
        basis = if convcrit isa AdaptiveCrossApproximation.LeaveOneOutEstimatorFunctor
            leastsquaresbasis(
                A,
                permutation,
                rank,
                view(convcrit.Q, 1:n, :),
                convcrit.Rq,
                view(convcrit.Z, 1:m, :),
                convcrit.checkedrank,
                convcrit.zrank,
            )
        else
            leastsquaresbasis(
                A, permutation, rank, view(Q, 1:n, :), Rq, view(Z, 1:m, :), 0, 0
            )
        end

        if isleaf(subtree, s)
            bases[s] = permutedims(basis)
        else
            children = nodechildren[i]
            nodetransfers = Vector{Matrix{T}}(undef, length(children))
            for j in eachindex(children)
                nodetransfers[j] = permutedims(view(basis, childranges[i][j], :))
            end
            transfer[s] = nodetransfers
        end
        next!(pbar)
    end
    return nothing
end

"""
    leastsquaresbasis(A, rowpivots, k, Q, Rq, Z, checkedrank, zrank)

Least-squares basis `U = S * pinv(S[I, :])` of a block `S` after `k` steps of the fully
pivoted ACA, computed from the overwritten block `A` alone: its first `k` rows span the
pivot rows `S[I, :]`, its multipliers below the diagonal form the unit lower factor `L`
and its trailing block is the residual `R`. With `Q` an orthonormal basis of the pivot
rows' adjoint, `= Q * Rq`, and `Z = R * Q`,

    U = (L + [0; Z * inv(Rq)']) * inv(L[1:k, :])

in the ACA's row order; `rowpivots` is its full row permutation, and `U[I, :]` is the
identity. `Q` and `Rq` are used as given up to `checkedrank` and `Z` if `zrank == k`, as
left by `AdaptiveCrossApproximation.LeaveOneOutEstimator`; the rest is computed here.
"""
function leastsquaresbasis(
    A::AbstractMatrix{T}, rowpivots, k, Q, Rq, Z, checkedrank, zrank
) where {T}
    m, n = size(A)
    basis = zeros(T, m, k)
    k == 0 && return basis
    for l in (checkedrank + 1):k
        AdaptiveCrossApproximation._pivotrowdirection!(Q, Rq, A, l)
    end
    rows = (k + 1):m
    if k == n
        fill!(view(Z, rows, 1:k), zero(T))
    elseif zrank != k
        mul!(view(Z, rows, 1:k), view(A, rows, (k + 1):n), view(Q, (k + 1):n, 1:k))
    end
    @inbounds for l in k:-1:1  # Z Rq^{-H}
        for p in (l + 1):k
            r = conj(Rq[l, p])
            @simd for i in rows
                Z[i, l] -= Z[i, p] * r
            end
        end
        d = inv(conj(Rq[l, l]))
        @simd for i in rows
            Z[i, l] *= d
        end
    end
    @inbounds for l in 1:k  # + L
        d = inv(A[l, l])
        @simd for i in rows
            Z[i, l] += A[i, l] * d
        end
    end
    @inbounds for l in k:-1:1  # times L11^{-1}
        for p in (l + 1):k
            c = A[p, l] / A[l, l]
            @simd for i in rows
                Z[i, l] -= Z[i, p] * c
            end
        end
    end
    @inbounds for l in 1:k
        basis[rowpivots[l], l] = one(T)
        for i in rows
            basis[rowpivots[i], l] = Z[i, l]
        end
    end
    return basis
end

function testbases(
    compressor::BatchedBottomUp,
    farmatrix::AbstractKernelMatrix{T},
    tree::BlockTree,
    fardata::FarData;
    ntasks::Integer=Threads.nthreads(),
    maxrank=40,
    pbar=Progress(0; enabled=false),
) where {T}
    _useweights(compressor) && throw(
        ArgumentError("stratified column weights are only supported with DirectionalData")
    )
    scheduler = _scheduler(ntasks)
    farpivots = Vector{Vector{Int}}(undef, numberofnodes(testtree(tree)))
    @tasks for t in eachindex(farpivots)
        @set scheduler = scheduler
        Ft = farfield(testtree(tree), fardata, t)
        if !isempty(Ft)
            tvalues = H2Trees.values(testtree(tree), t)
            farpivots[t] = _selectfarpivots(
                compressor.selector, tvalues, Ft, trialtree(tree), maxrank
            )
        end
    end

    tpivots = [Int[] for _ in 1:numberofnodes(testtree(tree))]
    bases = Vector{Matrix{T}}(undef, numberofnodes(testtree(tree)))
    transfer = Vector{Vector{Matrix{T}}}(undef, numberofnodes(testtree(tree)))
    level_transfer_nodes = [Int[] for _ in 1:length(levels(testtree(tree)))]

    for level in reverse(levels(testtree(tree)))
        testclusters = collect(LevelIterator(testtree(tree), level))
        activeclusters = filter(
            t -> isassigned(farpivots, t) && !isempty(farpivots[t]), testclusters
        )
        isempty(activeclusters) && continue

        # Rows of each block: the points of a leaf, the pivots of the children otherwise.
        # `childranges[i][j]` is the range of child j in `tvalues[i]`.
        tvalues = Vector{Vector{Int}}(undef, length(activeclusters))
        childranges = Vector{Vector{UnitRange{Int}}}(undef, length(activeclusters))
        nodechildren = Vector{Vector{Int}}(undef, length(activeclusters))
        for (i, t) in enumerate(activeclusters)
            if isleaf(testtree(tree), t)
                tvalues[i] = H2Trees.values(testtree(tree), t)
                childranges[i] = UnitRange{Int}[]
                nodechildren[i] = Int[]
            else
                children = collect(H2Trees.ChildIterator(testtree(tree), t))
                vals = Int[]
                ranges = Vector{UnitRange{Int}}(undef, length(children))
                for (j, child) in enumerate(children)
                    start = length(vals) + 1
                    append!(vals, tpivots[child])
                    ranges[j] = start:length(vals)
                end
                tvalues[i] = vals
                childranges[i] = ranges
                nodechildren[i] = children
            end
        end
        blockpivots = [farpivots[t] for t in activeclusters]

        # Phase 2 — one block per active node (own tvalues × its farpivots).
        t_assemble = @elapsed storage = assemble_level(
            farmatrix, tvalues, blockpivots; maxrank=maxrank, ntasks=ntasks
        )

        # Phase 3 — select pivots (batched ACA), then build the leaf basis or
        # transfer matrices straight from the assembled level.
        t_compress = @elapsed compresslevel_test!(
            compressor.fit,
            compressor.compressor,
            storage,
            testtree(tree),
            activeclusters,
            tvalues,
            blockpivots,
            childranges,
            nodechildren,
            tpivots,
            bases,
            transfer,
            maxrank,
            pbar;
            scheduler=scheduler,
        )
        _batched_timing() && println(
            "[batchedbottomup test] level $level: $(length(activeclusters)) blocks | ",
            "assemble=$(round(t_assemble; digits=4))s | ",
            "compress(aca+basis/transfer)=$(round(t_compress; digits=4))s",
        )

        sizehint!(level_transfer_nodes[level], length(testclusters))
        @inbounds for t in testclusters
            if !isleaf(testtree(tree), t) && isassigned(transfer, t)
                push!(level_transfer_nodes[level], t)
            end
        end
    end

    basis_store = _build_basis_storage(bases)
    transfer_store = _build_transfer_storage(transfer, level_transfer_nodes, testtree(tree))
    return basis_store, transfer_store, tpivots
end

function trialbases(
    compressor::BatchedBottomUp,
    farmatrix::AbstractKernelMatrix{T},
    tree::BlockTree,
    fardata::FarData;
    ntasks::Integer=Threads.nthreads(),
    maxrank=40,
    pbar=Progress(0; enabled=false),
) where {T}
    _useweights(compressor) && throw(
        ArgumentError("stratified column weights are only supported with DirectionalData")
    )
    scheduler = _scheduler(ntasks)
    farpivots = Vector{Vector{Int}}(undef, numberofnodes(trialtree(tree)))
    @tasks for s in eachindex(farpivots)
        @set scheduler = scheduler
        Fs = farfield(trialtree(tree), fardata, s)
        if !isempty(Fs)
            svalues = H2Trees.values(trialtree(tree), s)
            farpivots[s] = _selectfarpivots(
                compressor.selector, svalues, Fs, testtree(tree), maxrank
            )
        end
    end

    spivots = [Int[] for _ in 1:numberofnodes(trialtree(tree))]
    bases = Vector{Matrix{T}}(undef, numberofnodes(trialtree(tree)))
    transfer = Vector{Vector{Matrix{T}}}(undef, numberofnodes(trialtree(tree)))
    level_transfer_nodes = [Int[] for _ in 1:length(levels(trialtree(tree)))]

    for level in reverse(levels(trialtree(tree)))
        trialclusters = collect(LevelIterator(trialtree(tree), level))
        activeclusters = filter(
            s -> isassigned(farpivots, s) && !isempty(farpivots[s]), trialclusters
        )
        isempty(activeclusters) && continue

        # Columns of each block, as the rows in testbases.
        svalues = Vector{Vector{Int}}(undef, length(activeclusters))
        childranges = Vector{Vector{UnitRange{Int}}}(undef, length(activeclusters))
        nodechildren = Vector{Vector{Int}}(undef, length(activeclusters))
        for (i, s) in enumerate(activeclusters)
            if isleaf(trialtree(tree), s)
                svalues[i] = H2Trees.values(trialtree(tree), s)
                childranges[i] = UnitRange{Int}[]
                nodechildren[i] = Int[]
            else
                children = collect(H2Trees.ChildIterator(trialtree(tree), s))
                vals = Int[]
                ranges = Vector{UnitRange{Int}}(undef, length(children))
                for (j, child) in enumerate(children)
                    start = length(vals) + 1
                    append!(vals, spivots[child])
                    ranges[j] = start:length(vals)
                end
                svalues[i] = vals
                childranges[i] = ranges
                nodechildren[i] = children
            end
        end
        blockpivots = [farpivots[s] for s in activeclusters]

        # Evaluate K[far test pivots, own trial values] through transposed
        # output views, keeping own trial values on rows for compression.
        t_assemble = @elapsed storage = assemble_level(
            farmatrix, svalues, blockpivots; maxrank=maxrank, ntasks=ntasks, transposed=true
        )

        # Compress trial-index rows, then store factors in trial orientation.
        t_compress = @elapsed compresslevel_trial!(
            compressor.fit,
            compressor.compressor,
            storage,
            trialtree(tree),
            activeclusters,
            svalues,
            blockpivots,
            childranges,
            nodechildren,
            spivots,
            bases,
            transfer,
            maxrank,
            pbar;
            scheduler=scheduler,
        )
        _batched_timing() && println(
            "[batchedbottomup trial] level $level: $(length(activeclusters)) blocks | ",
            "assemble=$(round(t_assemble; digits=4))s | ",
            "compress(aca+basis/transfer)=$(round(t_compress; digits=4))s",
        )

        sizehint!(level_transfer_nodes[level], length(trialclusters))
        @inbounds for s in trialclusters
            if !isleaf(trialtree(tree), s) && isassigned(transfer, s)
                push!(level_transfer_nodes[level], s)
            end
        end
    end

    basis_store = _build_basis_storage(bases)
    transfer_store = _build_transfer_storage(
        transfer, level_transfer_nodes, trialtree(tree)
    )
    return basis_store, transfer_store, spivots
end

# wideband nca (CPU)

# The directional level step differs from `compresslevel_*!` only in the target index (the
# direction index instead of the node), the basis decision (`isbasisnode` instead of
# `isleaf`) and the progress step. A good next step is to treat every (cluster, direction)
# as a cluster of its own, `FarData` being the case of one direction per cluster: both
# could then share `testbases`/`trialbases` and `compresslevel_*!`, the GPU methods
# included, and the `dircompresslevel_*!` below would go away.
function dircompresslevel_test!(fit, cfg, storage, args::Vararg{Any,11}; kwargs...)
    return throw(
        ArgumentError(
            "dircompresslevel_test! is not implemented for $(typeof(fit)), " *
            "$(typeof(cfg)) and $(typeof(storage)).",
        ),
    )
end

function dircompresslevel_trial!(fit, cfg, storage, args::Vararg{Any,11}; kwargs...)
    return throw(
        ArgumentError(
            "dircompresslevel_trial! is not implemented for $(typeof(fit)), " *
            "$(typeof(cfg)) and $(typeof(storage)).",
        ),
    )
end

"""
    dircompresslevel_test!(fit, cfg, storage, activediridcs, isbasisnodes, tvalues,
                           blockpivots, childranges, tpivots, bases, transfer,
                           maxrank, progresssteps, pbar; scheduler, blockweights)

Phase 3 (test side) for [`DirectionalData`](@ref): as [`compresslevel_test!`], with one
block per (cluster, direction) written by its direction index, a basis where
`isbasisnodes` says so and `progresssteps` per block. `blockweights[i]` are the column
weights of block `i` for a full-pivoted ACA (default `nothing`: none).
"""
function dircompresslevel_test!(
    ::CrossFit,
    cfg,
    storage::AbstractVector{<:AbstractMatrix{T}},
    activediridcs,
    isbasisnodes,
    tvalues,
    blockpivots,
    childranges,
    tpivots,
    bases,
    transfer,
    maxrank::Int,
    progresssteps,
    pbar;
    scheduler=SerialScheduler(),
    blockweights=nothing,
) where {T}
    maxrows = maximum(length, tvalues)
    maxcols = maximum(size(block, 2) for block in storage)
    @tasks for i in eachindex(activediridcs)
        @set scheduler = scheduler
        @local scratch = Matrix{T}(undef, maxrows, maxcols)

        diridx = activediridcs[i]
        m, n = size(storage[i])
        Ascratch = view(scratch, 1:m, 1:n)
        copyto!(Ascratch, storage[i])
        _, rowpivots, colpivots = _compressblock(
            cfg, Ascratch, maxrank, tvalues[i], blockpivots[i],
            _blockweights(blockweights, i),
        )

        tpivots[diridx] = tvalues[i][rowpivots]
        localbuffer = storage[i][:, colpivots]
        if isbasisnodes[i]
            bases[diridx] = nestedtestbasis(collect(1:m), rowpivots, localbuffer)
        else
            nodetransfers = Vector{Matrix{T}}(undef, length(childranges[i]))
            for j in eachindex(nodetransfers)
                nodetransfers[j] = testtransfer(rowpivots, childranges[i][j], localbuffer)
            end
            transfer[diridx] = nodetransfers
        end
        next!(pbar; step=progresssteps[i])
    end
    return nothing
end

function dircompresslevel_test!(
    ::LeastSquaresFit,
    cfg::FullPivotingACA,
    storage::AbstractVector{<:AbstractMatrix{T}},
    activediridcs,
    isbasisnodes,
    tvalues,
    blockpivots,
    childranges,
    tpivots,
    bases,
    transfer,
    maxrank::Int,
    progresssteps,
    pbar;
    scheduler=SerialScheduler(),
    blockweights=nothing,
) where {T}
    maxrows = maximum(length, tvalues)
    maxcols = maximum(size(block, 2) for block in storage)
    # The leave-one-out criterion holds its own pivot-row basis and R Q.
    r = if cfg.convergence isa AdaptiveCrossApproximation.LeaveOneOutEstimator
        0
    else
        min(maxrows, maxcols)
    end
    @tasks for i in eachindex(activediridcs)
        @set scheduler = scheduler
        @local begin
            compressor = cfg(storage[1], maxrows, maxcols, maxrank)
            # Pivot-row basis and R Q unless the criterion holds them.
            Q, Rq, Z = zeros(T, maxcols, r), zeros(T, r, r), zeros(T, maxrows, r)
        end

        diridx = activediridcs[i]
        A = storage[i]
        m, n = size(A)
        rank, rowpivots, _ = _compressblock(
            compressor, A, maxrank, tvalues[i], blockpivots[i],
            _blockweights(blockweights, i),
        )
        tpivots[diridx] = tvalues[i][rowpivots]

        permutation = compressor.pivoting.rowpivots
        convcrit = compressor.convergence
        basis = if convcrit isa AdaptiveCrossApproximation.LeaveOneOutEstimatorFunctor
            leastsquaresbasis(
                A,
                permutation,
                rank,
                view(convcrit.Q, 1:n, :),
                convcrit.Rq,
                view(convcrit.Z, 1:m, :),
                convcrit.checkedrank,
                convcrit.zrank,
            )
        else
            leastsquaresbasis(
                A, permutation, rank, view(Q, 1:n, :), Rq, view(Z, 1:m, :), 0, 0
            )
        end

        if isbasisnodes[i]
            bases[diridx] = basis
        else
            nodetransfers = Vector{Matrix{T}}(undef, length(childranges[i]))
            for j in eachindex(nodetransfers)
                nodetransfers[j] = basis[childranges[i][j], :]
            end
            transfer[diridx] = nodetransfers
        end
        next!(pbar; step=progresssteps[i])
    end
    return nothing
end

"""
    dircompresslevel_trial!(fit, cfg, storage, activediridcs, isbasisnodes, svalues,
                            blockpivots, childranges, spivots, bases, transfer,
                            maxrank, progresssteps, pbar; scheduler, blockweights)

Phase 3 (trial side) for [`DirectionalData`](@ref): mirrors
[`dircompresslevel_test!`] in trial orientation, as [`compresslevel_trial!`].
"""
function dircompresslevel_trial!(
    ::CrossFit,
    cfg,
    storage::AbstractVector{<:AbstractMatrix{T}},
    activediridcs,
    isbasisnodes,
    svalues,
    blockpivots,
    childranges,
    spivots,
    bases,
    transfer,
    maxrank::Int,
    progresssteps,
    pbar;
    scheduler=SerialScheduler(),
    blockweights=nothing,
) where {T}
    maxrows = maximum(length, svalues)
    maxcols = maximum(size(block, 2) for block in storage)
    @tasks for i in eachindex(activediridcs)
        @set scheduler = scheduler
        @local scratch = Matrix{T}(undef, maxrows, maxcols)

        diridx = activediridcs[i]
        m, n = size(storage[i])
        Ascratch = view(scratch, 1:m, 1:n)
        copyto!(Ascratch, storage[i])
        _, rowpivots, colpivots = _compressblock(
            cfg, Ascratch, maxrank, svalues[i], blockpivots[i],
            _blockweights(blockweights, i),
        )

        spivots[diridx] = svalues[i][rowpivots]
        localbuffer = Matrix(transpose(storage[i][:, colpivots]))
        if isbasisnodes[i]
            bases[diridx] = nestedtrialbasis(collect(1:m), rowpivots, localbuffer)
        else
            nodetransfers = Vector{Matrix{T}}(undef, length(childranges[i]))
            for j in eachindex(nodetransfers)
                nodetransfers[j] = trialtransfer(rowpivots, childranges[i][j], localbuffer)
            end
            transfer[diridx] = nodetransfers
        end
        next!(pbar; step=progresssteps[i])
    end
    return nothing
end

function dircompresslevel_trial!(
    ::LeastSquaresFit,
    cfg::FullPivotingACA,
    storage::AbstractVector{<:AbstractMatrix{T}},
    activediridcs,
    isbasisnodes,
    svalues,
    blockpivots,
    childranges,
    spivots,
    bases,
    transfer,
    maxrank::Int,
    progresssteps,
    pbar;
    scheduler=SerialScheduler(),
    blockweights=nothing,
) where {T}
    maxrows = maximum(length, svalues)
    maxcols = maximum(size(block, 2) for block in storage)
    # The leave-one-out criterion holds its own pivot-row basis and R Q.
    r = if cfg.convergence isa AdaptiveCrossApproximation.LeaveOneOutEstimator
        0
    else
        min(maxrows, maxcols)
    end
    @tasks for i in eachindex(activediridcs)
        @set scheduler = scheduler
        @local begin
            compressor = cfg(storage[1], maxrows, maxcols, maxrank)
            # Pivot-row basis and R Q unless the criterion holds them.
            Q, Rq, Z = zeros(T, maxcols, r), zeros(T, r, r), zeros(T, maxrows, r)
        end

        diridx = activediridcs[i]
        A = storage[i]
        m, n = size(A)
        rank, rowpivots, _ = _compressblock(
            compressor, A, maxrank, svalues[i], blockpivots[i],
            _blockweights(blockweights, i),
        )
        spivots[diridx] = svalues[i][rowpivots]

        permutation = compressor.pivoting.rowpivots
        convcrit = compressor.convergence
        basis = if convcrit isa AdaptiveCrossApproximation.LeaveOneOutEstimatorFunctor
            leastsquaresbasis(
                A,
                permutation,
                rank,
                view(convcrit.Q, 1:n, :),
                convcrit.Rq,
                view(convcrit.Z, 1:m, :),
                convcrit.checkedrank,
                convcrit.zrank,
            )
        else
            leastsquaresbasis(
                A, permutation, rank, view(Q, 1:n, :), Rq, view(Z, 1:m, :), 0, 0
            )
        end

        if isbasisnodes[i]
            bases[diridx] = permutedims(basis)
        else
            nodetransfers = Vector{Matrix{T}}(undef, length(childranges[i]))
            for j in eachindex(nodetransfers)
                nodetransfers[j] = permutedims(view(basis, childranges[i][j], :))
            end
            transfer[diridx] = nodetransfers
        end
        next!(pbar; step=progresssteps[i])
    end
    return nothing
end

function testbases(
    compressor::BatchedBottomUp,
    farmatrix::AbstractKernelMatrix{T},
    tree::BlockTree,
    fardata::DirectionalData;
    ntasks::Integer=Threads.nthreads(),
    maxrank=40,
    pbar=Progress(0; enabled=false),
) where {T}
    scheduler = _scheduler(ntasks)
    subtree = testtree(tree)

    # Phase 1: select far pivots independently for every (cluster, direction).
    farpivots = Vector{Vector{Int}}(undef, length(fardata.dirs))
    useweights = _useweights(compressor)
    farweights = Vector{Vector{real(T)}}(undef, useweights ? length(fardata.dirs) : 0)
    @tasks for t in 1:numberofnodes(subtree)
        @set scheduler = scheduler
        @local functor = _reusablefunctor(compressor.selector, maxrank)
        tvalues = H2Trees.values(subtree, t)
        for diridx in dirrange(fardata, t)
            Ft = dirfarfield(subtree, fardata, t, fardata.dirs[diridx])
            if !isempty(Ft)
                farpivots[diridx] = _selectfarpivots(
                    compressor.selector, tvalues, Ft, trialtree(tree), maxrank, functor
                )
                useweights && !isempty(farpivots[diridx]) &&
                    (farweights[diridx] = _farweights(functor, farpivots[diridx]))
            end
        end
    end

    tpivots = [Int[] for _ in eachindex(fardata.dirs)]
    bases = Vector{Matrix{T}}(undef, length(fardata.dirs))
    basescount = zeros(Int, length(subtree.nodes))
    transfer = Vector{Vector{Matrix{T}}}(undef, length(fardata.dirs))
    transfercount = zeros(Int, length(subtree.nodes))
    transferdirs = Vector{Vector{Int}}(undef, length(fardata.dirs))
    level_transfer_diridcs = [Int[] for _ in 1:length(levels(subtree))]
    level_transfer_groupsizes = [Int[] for _ in 1:length(levels(subtree))]
    nleaves = count(n -> isleaf(subtree, n), 1:numberofnodes(subtree))

    # Phases 2 and 3: flatten all active directions of a level into one batch.
    for level in reverse(levels(subtree))
        testclusters = collect(LevelIterator(subtree, level))
        hflevelstep = max(1, nleaves ÷ length(testclusters))

        activediridcs = Int[]
        isbasisnodes = Bool[]
        tvalues = Vector{Vector{Int}}()
        childranges = Vector{Vector{UnitRange{Int}}}()
        blockpivots = Vector{Vector{Int}}()
        blockweights = Vector{Vector{real(T)}}()
        progresssteps = Int[]

        for t in testclusters
            for (localdiridx, diridx) in enumerate(dirrange(fardata, t))
                isassigned(farpivots, diridx) || continue
                isempty(farpivots[diridx]) && continue

                push!(activediridcs, diridx)
                push!(blockpivots, farpivots[diridx])
                useweights && push!(blockweights, farweights[diridx])
                push!(progresssteps, fardata.dirs[diridx] == 0 ? 1 : hflevelstep)

                basisnode = isbasisnode(subtree, fardata, t, fardata.dirs[diridx])
                push!(isbasisnodes, basisnode)
                if basisnode
                    push!(tvalues, H2Trees.values(subtree, t))
                    push!(childranges, UnitRange{Int}[])
                    basescount[t] += 1
                else
                    vals = Int[]
                    ranges = UnitRange{Int}[]
                    childrendirs = Int[]
                    for child in H2Trees.ChildIterator(subtree, t)
                        cdiridx = dirmap(fardata, child)[localdiridx]
                        cglobalidx = dirrange(fardata, child)[cdiridx]
                        start = length(vals) + 1
                        append!(vals, tpivots[cglobalidx])
                        push!(ranges, start:length(vals))
                        push!(childrendirs, cglobalidx)
                    end
                    push!(tvalues, vals)
                    push!(childranges, ranges)
                    transferdirs[diridx] = childrendirs
                    transfercount[t] += 1
                end
            end
        end

        if !isempty(activediridcs)
            t_assemble = @elapsed storage = assemble_level(
                farmatrix, tvalues, blockpivots; maxrank=maxrank, ntasks=ntasks
            )

            t_compress = @elapsed dircompresslevel_test!(
                compressor.fit,
                compressor.compressor,
                storage,
                activediridcs,
                isbasisnodes,
                tvalues,
                blockpivots,
                childranges,
                tpivots,
                bases,
                transfer,
                maxrank,
                progresssteps,
                pbar;
                scheduler=scheduler,
                blockweights=useweights ? blockweights : nothing,
            )
            _batched_timing() && println(
                "[batchedbottomup directional test] level $level: ",
                "$(length(activediridcs)) blocks | ",
                "assemble=$(round(t_assemble; digits=4))s | ",
                "compress(aca+basis/transfer)=$(round(t_compress; digits=4))s",
            )
        end

        sizehint!(level_transfer_diridcs[level], sum(transfercount[testclusters]))
        for t in testclusters
            groupsize = 0
            for diridx in dirrange(fardata, t)
                if isassigned(transfer, diridx)
                    push!(level_transfer_diridcs[level], diridx)
                    groupsize += 1
                end
            end
            groupsize > 0 && push!(level_transfer_groupsizes[level], groupsize)
        end
    end

    basis_store = _build_dirbasis_storage(bases, basescount)
    transfer_store = _build_dirtransfer_storage(
        transfer, transferdirs, level_transfer_diridcs, level_transfer_groupsizes
    )
    return basis_store, transfer_store, tpivots
end

function trialbases(
    compressor::BatchedBottomUp,
    farmatrix::AbstractKernelMatrix{T},
    tree::BlockTree,
    fardata::DirectionalData;
    ntasks::Integer=Threads.nthreads(),
    maxrank=40,
    pbar=Progress(0; enabled=false),
) where {T}
    scheduler = _scheduler(ntasks)
    subtree = trialtree(tree)

    # Phase 1: select far pivots independently for every (cluster, direction).
    farpivots = Vector{Vector{Int}}(undef, length(fardata.dirs))
    useweights = _useweights(compressor)
    farweights = Vector{Vector{real(T)}}(undef, useweights ? length(fardata.dirs) : 0)
    @tasks for s in 1:numberofnodes(subtree)
        @set scheduler = scheduler
        @local functor = _reusablefunctor(compressor.selector, maxrank)
        svalues = H2Trees.values(subtree, s)
        for diridx in dirrange(fardata, s)
            Fs = dirfarfield(subtree, fardata, s, fardata.dirs[diridx])
            if !isempty(Fs)
                farpivots[diridx] = _selectfarpivots(
                    compressor.selector, svalues, Fs, testtree(tree), maxrank, functor
                )
                useweights && !isempty(farpivots[diridx]) &&
                    (farweights[diridx] = _farweights(functor, farpivots[diridx]))
            end
        end
    end

    spivots = [Int[] for _ in eachindex(fardata.dirs)]
    bases = Vector{Matrix{T}}(undef, length(fardata.dirs))
    basescount = zeros(Int, length(subtree.nodes))
    transfer = Vector{Vector{Matrix{T}}}(undef, length(fardata.dirs))
    transfercount = zeros(Int, length(subtree.nodes))
    transferdirs = Vector{Vector{Int}}(undef, length(fardata.dirs))
    level_transfer_diridcs = [Int[] for _ in 1:length(levels(subtree))]
    level_transfer_groupsizes = [Int[] for _ in 1:length(levels(subtree))]
    nleaves = count(n -> isleaf(subtree, n), 1:numberofnodes(subtree))

    # Phases 2 and 3: mirror the directional test-side traversal.
    for level in reverse(levels(subtree))
        trialclusters = collect(LevelIterator(subtree, level))
        hflevelstep = max(1, nleaves ÷ length(trialclusters))

        activediridcs = Int[]
        isbasisnodes = Bool[]
        svalues = Vector{Vector{Int}}()
        childranges = Vector{Vector{UnitRange{Int}}}()
        blockpivots = Vector{Vector{Int}}()
        blockweights = Vector{Vector{real(T)}}()
        progresssteps = Int[]

        for s in trialclusters
            for (localdiridx, diridx) in enumerate(dirrange(fardata, s))
                isassigned(farpivots, diridx) || continue
                isempty(farpivots[diridx]) && continue

                push!(activediridcs, diridx)
                push!(blockpivots, farpivots[diridx])
                useweights && push!(blockweights, farweights[diridx])
                push!(progresssteps, fardata.dirs[diridx] == 0 ? 1 : hflevelstep)

                basisnode = isbasisnode(subtree, fardata, s, fardata.dirs[diridx])
                push!(isbasisnodes, basisnode)
                if basisnode
                    push!(svalues, H2Trees.values(subtree, s))
                    push!(childranges, UnitRange{Int}[])
                    basescount[s] += 1
                else
                    vals = Int[]
                    ranges = UnitRange{Int}[]
                    childrendirs = Int[]
                    for child in H2Trees.ChildIterator(subtree, s)
                        cdiridx = dirmap(fardata, child)[localdiridx]
                        cglobalidx = dirrange(fardata, child)[cdiridx]
                        start = length(vals) + 1
                        append!(vals, spivots[cglobalidx])
                        push!(ranges, start:length(vals))
                        push!(childrendirs, cglobalidx)
                    end
                    push!(svalues, vals)
                    push!(childranges, ranges)
                    transferdirs[diridx] = childrendirs
                    transfercount[s] += 1
                end
            end
        end

        if !isempty(activediridcs)
            t_assemble = @elapsed storage = assemble_level(
                farmatrix,
                svalues,
                blockpivots;
                maxrank=maxrank,
                ntasks=ntasks,
                transposed=true,
            )

            t_compress = @elapsed dircompresslevel_trial!(
                compressor.fit,
                compressor.compressor,
                storage,
                activediridcs,
                isbasisnodes,
                svalues,
                blockpivots,
                childranges,
                spivots,
                bases,
                transfer,
                maxrank,
                progresssteps,
                pbar;
                scheduler=scheduler,
                blockweights=useweights ? blockweights : nothing,
            )
            _batched_timing() && println(
                "[batchedbottomup directional trial] level $level: ",
                "$(length(activediridcs)) blocks | ",
                "assemble=$(round(t_assemble; digits=4))s | ",
                "compress(aca+basis/transfer)=$(round(t_compress; digits=4))s",
            )
        end

        sizehint!(level_transfer_diridcs[level], sum(transfercount[trialclusters]))
        for s in trialclusters
            groupsize = 0
            for diridx in dirrange(fardata, s)
                if isassigned(transfer, diridx)
                    push!(level_transfer_diridcs[level], diridx)
                    groupsize += 1
                end
            end
            groupsize > 0 && push!(level_transfer_groupsizes[level], groupsize)
        end
    end

    basis_store = _build_dirbasis_storage(bases, basescount)
    transfer_store = _build_dirtransfer_storage(
        transfer, transferdirs, level_transfer_diridcs, level_transfer_groupsizes
    )
    return basis_store, transfer_store, spivots
end
