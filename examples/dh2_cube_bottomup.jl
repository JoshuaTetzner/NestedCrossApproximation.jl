using AdaptiveCrossApproximation
using BEAST
using CompScienceMeshes
using H2Trees
using NestedCrossApproximation: BottomUp, PetrovGalerkinNCA, isnearwideband
using ParallelKMeans
using Random

# A unit cube with about 50,000 Raviart--Thomas unknowns.
h = 1 / 53
Γ = meshcuboid(1.0, 1.0, 1.0, h)
X = raviartthomas(Γ)
println("Number of unknowns: ", length(X))

# Ten elements per wavelength.
λ = 10h
k = 2π / λ
operator = Maxwell3D.singlelayer(; wavenumber=k)

function treebuilder()
    return KMeansTreeBuilder(;
        numberofclusters=2,
        minvalues=100,
        splitterkwargs=(; rng=MersenneTwister(1)),
    )
end

tree = BlockTree(
    KMeansTree(X.pos; builder=treebuilder()),
    KMeansTree(X.pos; builder=treebuilder()),
)

tol = 1e-3
convergence = FNormExtrapolator(tol)
testpivoting = TreeMimicryPivoting(X.pos, X.pos, H2Trees.trialtree(tree))
trialpivoting = TreeMimicryPivoting(X.pos, X.pos, H2Trees.testtree(tree))

testcompressor = BottomUp(;
    factorization=IACA(MaximumValue(), testpivoting, convergence),
)
trialcompressor = BottomUp(;
    factorization=IACA(trialpivoting, MaximumValue(), convergence),
)

dh2matrix = PetrovGalerkinNCA(
    operator,
    X,
    X,
    tree;
    isnear=isnearwideband(k),
    testcompressor,
    trialcompressor,
    maxrank=80,
    verbose=true,
)
