using Test
using NestedCrossApproximation

struct UnsupportedKernelMatrix <: NestedCrossApproximation.AbstractKernelMatrix{Float64} end
struct UnsupportedCompressor end
struct UnsupportedFarData end

@testset "abstractcompressor.jl" begin
    @testset "testbases and trialbases" begin
        kernelmatrix = NestedCrossApproximation.AbstractKernelMatrix
        blocktree = NestedCrossApproximation.BlockTree
        topdown = NestedCrossApproximation.TopDown
        bottomup = NestedCrossApproximation.BottomUp
        batchedbottomup = NestedCrossApproximation.BatchedBottomUp
        plain = NestedCrossApproximation.FarData
        directional = NestedCrossApproximation.DirectionalData

        for bases in
            (NestedCrossApproximation.testbases, NestedCrossApproximation.trialbases)
            @test hasmethod(bases, Tuple{topdown,kernelmatrix,blocktree,plain})
            @test hasmethod(bases, Tuple{bottomup,kernelmatrix,blocktree,plain})
            @test hasmethod(bases, Tuple{batchedbottomup,kernelmatrix,blocktree,plain})
            @test hasmethod(bases, Tuple{bottomup,kernelmatrix,blocktree,directional})
            @test hasmethod(
                bases, Tuple{batchedbottomup,kernelmatrix,blocktree,directional}
            )
            @test_throws ArgumentError bases(
                UnsupportedCompressor(),
                UnsupportedKernelMatrix(),
                blocktree(nothing, nothing),
                UnsupportedFarData(),
            )
        end

        @test_throws ArgumentError NestedCrossApproximation._basesworkload(
            UnsupportedCompressor(), nothing, UnsupportedFarData()
        )
    end
end
