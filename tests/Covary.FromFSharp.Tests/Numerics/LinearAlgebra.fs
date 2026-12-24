module Covary.FromFSharp.Tests.LinearAlgebra

open System
open System.Numerics
open Xunit
open Covary.Numerics.LinearAlgebra

// .NET has a Vector<T> of its own, so Covary comes after System.Numerics
let rows = [| [| 2.0; 1.0 |]; [| 1.0; 2.0 |] |]
let a = Matrix<float>.From rows
let b = [| 4.0; 5.0 |] // a * (1, 2)
let identity = Matrix<float>.Identity 2

let vector (values: float[]) = Vector<float>.From values

/// Compares entry by entry, with a little room for rounding.
let same (expected: float[]) (actual: Vector<float>) =
    Assert.Equal(expected.Length, actual.Length)
    for i in 0 .. expected.Length - 1 do
        Assert.Equal(expected[i], actual[i], 1e-9)

let sameMatrix (expected: Matrix<float>) (actual: Matrix<float>) =
    Assert.Equal(expected.Rows, actual.Rows)
    Assert.Equal(expected.Columns, actual.Columns)
    Assert.Equal(0.0, MatrixOperations.get_FrobeniusNorm (expected - actual), 1e-9)

[<Fact>]
let Vector_MadeInEveryWay_HasItsEntries () =
    same [| 1.0; 2.0 |] (Vector<float>.From(ReadOnlySpan [| 1.0; 2.0 |]))
    same [| 0.0; 1.0 |] (Vector<float>.Create(2, fun i -> float i))
    same [| 0.0; 0.0 |] (Vector<float>(2))
    same [| 4.0; 5.0; 4.0; 5.0 |] (Vector<float>.Concat(vector b, vector b))

[<Fact>]
let Vector_ReadInEveryWay_GivesItsEntries () =
    let v = vector [| 1.0; 2.0; 3.0; 4.0 |]

    // a range of .NET leaves out its end, and 1..2 of F# does not work here
    same [| 2.0; 3.0 |] v[Range(1, 3)]
    // a loop goes over a span, so it cannot be inside [ ] or seq
    let mutable sum = 0.0
    for entry in v do
        sum <- sum + entry
    Assert.Equal(10.0, sum)
    Assert.Equal<float[]>([| 1.0; 2.0; 3.0; 4.0 |], v.ToArray())
    Assert.Equal(4, v.AsSpan().Length)
    let span: ReadOnlySpan<float> = Vector<float>.op_Implicit v
    Assert.Equal(4, span.Length)
    Assert.Equal("[1, 2, 3, 4]", string v)

[<Fact>]
let Vector_Changed_KeepsTheChange () =
    let v = Vector<float>(3)
    v[0] <- 5.0
    v.AsWritableSpan()[1] <- 6.0

    same [| 5.0; 6.0; 0.0 |] v

[<Fact>]
let Vector_InAlgebra_ActsOnEveryEntry () =
    let v, w = vector [| 1.0; 2.0 |], vector [| 3.0; 5.0 |]

    same [| 4.0; 7.0 |] (v + w)
    same [| 2.0; 3.0 |] (w - v)
    same [| -1.0; -2.0 |] -v
    same [| 2.0; 3.0 |] (v + 1.0)
    same [| 2.0; 3.0 |] (1.0 + v)
    same [| 0.0; 1.0 |] (v - 1.0)
    same [| 0.0; -1.0 |] (1.0 - v)
    same [| 2.0; 4.0 |] (v * 2.0)
    same [| 2.0; 4.0 |] (2.0 * v)
    same [| 0.5; 1.0 |] (v / 2.0)
    same [| 3.0; 10.0 |] (v.PointwiseMultiply w)
    Assert.Equal(13.0, v.Dot w)
    Assert.Equal(10.0, v.OuterProduct(w)[1, 1])

[<Fact>]
let Vector_Norms_AreCalledAsFunctions () =
    // v.Norm is an extension property, which F# does not see. Behind it is this function
    let v = vector [| 3.0; 4.0 |]
    let z = Vector<Complex>.From(ReadOnlySpan [| Complex(3.0, 4.0) |])

    Assert.Equal(5.0, VectorOperations.get_Norm v, 1e-12)
    Assert.Equal(25.0, VectorOperations.get_SquaredNorm v, 1e-12)
    Assert.Equal(5.0, VectorOperations.get_Norm z, 1e-12)
    Assert.Equal(25.0, VectorOperations.get_SquaredNorm z, 1e-12)
    Assert.Equal(25.0, z.InnerProduct(z).Real, 1e-12)

[<Fact>]
let Matrix_MadeInEveryWay_HasItsEntries () =
    sameMatrix a (Matrix<float>.Create(2, 2, fun i j -> if i = j then 2.0 else 1.0))
    sameMatrix a (Matrix<float>.CreateSymmetric(2, fun i j -> if i = j then 2.0 else 1.0))
    sameMatrix a (Matrix<float>.FromColumns rows)
    sameMatrix (a - a) (Matrix<float>(2, 2))

    let copy = a.Copy()
    copy[0, 1] <- 7.0
    Assert.Equal(7.0, copy[0, 1])
    Assert.Equal(1.0, a[0, 1])

[<Fact>]
let Matrix_ReadInEveryWay_GivesItsEntries () =
    let m = Matrix<float>.Create(2, 3, fun i j -> float (10 * i + j))

    Assert.Equal(11.0, m[1, 1])
    Assert.Equal(12.0, m.Row(1)[2])
    same [| 1.0; 11.0 |] (m.Column 1)
    same [| 0.0; 11.0 |] (m.Diagonal())
    Assert.Equal(3, m.Transpose().Rows)
    Assert.Equal<float list>([ 0.0; 10.0 ], [ for row in m -> row[0] ])
    Assert.Equal(4.0, a.Trace())

[<Fact>]
let Matrix_InAlgebra_FollowsTheRulesOfMatrices () =
    same [| 4.0; 5.0 |] (a * vector [| 1.0; 2.0 |])
    sameMatrix a (a * identity)
    sameMatrix (2.0 * a) (a + a)
    sameMatrix (a * 2.0) (a + a)
    sameMatrix (a / 2.0) (a - 0.5 * a)
    sameMatrix (a * -1.0) -a
    sameMatrix (2.0 * identity) (a.PointwiseMultiply identity)
    sameMatrix (3.0 * identity) (identity.ScaleRows(ReadOnlySpan [| 3.0; 3.0 |]))

[<Fact>]
let Matrix_InverseAndExponential_AreExtensions () =
    sameMatrix identity (a * a.PseudoInverse())
    sameMatrix identity ((a - a).Exponential())

[<Fact>]
let Factorizations_OfASymmetricMatrix_AllSolveIt () =
    let bothSides = Matrix<float>.FromColumns(ReadOnlySpan [| b; b |])
    let answers = Matrix<float>.FromColumns(ReadOnlySpan [| [| 1.0; 2.0 |]; [| 1.0; 2.0 |] |])
    let lu = Lu<float>.Factorize a
    let cholesky = Cholesky<float>.Factorize a
    let qr = Qr<float>.Factorize a

    same [| 1.0; 2.0 |] (lu.Solve b)
    same [| 1.0; 2.0 |] (cholesky.Solve b)
    same [| 1.0; 2.0 |] (qr.SolveClosest b)
    sameMatrix answers (lu.Solve bothSides)
    sameMatrix answers (cholesky.Solve bothSides)
    sameMatrix answers (qr.SolveClosest bothSides)
    Assert.Equal(3.0, lu.Determinant, 1e-12)
    Assert.False lu.IsSingular
    same [| 1.0; 2.0 |] (NonNegativeLeastSquares.SolveClosest<float>(a, b))

    // a Vector is also taken where a span is wanted
    same [| 1.0; 2.0 |] (lu.Solve(a * vector [| 1.0; 2.0 |]))

[<Fact>]
let Cholesky_Parts_MultiplyBackToTheMatrix () =
    let cholesky = Cholesky<float>.Factorize a

    sameMatrix a (cholesky.Lower * cholesky.Lower.Transpose())
    sameMatrix identity (a * cholesky.Inverse())
    sameMatrix identity (cholesky.SolveLower cholesky.Lower)
    same [| 1.0; 0.0 |] (cholesky.SolveLower(cholesky.Lower.Column 0))
    Assert.Equal(log 3.0, cholesky.LogDeterminant, 1e-12)

[<Fact>]
let CholeskyTryFactorize_InFSharp_ReturnsBothResults () =
    // an out argument that is left out comes back beside the result
    match Cholesky<float>.TryFactorize a with
    | true, cholesky -> Assert.Equal(2, cholesky.Lower.Rows)
    | false, _ -> Assert.Fail "the matrix is positive definite"

    let positive, _ = Cholesky<float>.TryFactorize(-a)
    Assert.False positive

[<Fact>]
let PivotedCholesky_OfAMatrixOfOnes_HasRank1 () =
    // L is the column (1, 1)
    let factor = PivotedCholesky<float>.Factorize(Matrix<float>.Create(2, 2, fun _ _ -> 1.0), tolerance = 1e-9)

    Assert.Equal(1, factor.Rank)
    same [| 3.0; 3.0 |] (factor.Multiply(ReadOnlySpan [| 3.0 |]))

[<Fact>]
let Eigenvalues_OfASymmetricMatrix_Are3And1 () =
    let symmetric = SymmetricEigen<float>.Factorize a
    let general = Eigen.Factorize a
    let twoMatrices = GeneralizedSymmetricEigen<float>.Factorize(a, identity)
    let hermitian = HermitianEigen.Factorize(Matrix<Complex>.Create(2, 2, fun i j -> Complex(a[i, j], 0.0)))
    let svd = Svd<float>.Factorize a

    same [| 3.0; 1.0 |] symmetric.Values
    same [| 3.0; 1.0 |] hermitian.Values
    same [| 3.0; 1.0 |] svd.Values
    Assert.Equal(4.0, twoMatrices.Values[0] + twoMatrices.Values[1], 1e-9)
    Assert.Equal(4.0, (general.Values[0] + general.Values[1]).Real, 1e-9)
    Assert.False general.IsNearlyDefective
    Assert.Equal(3.0, svd.ConditionNumber, 1e-9)
    Assert.Equal(2, svd.Rank)
    for size in [ symmetric.Vectors.Rows; twoMatrices.Vectors.Rows; general.Vectors.Rows; hermitian.Vectors.Rows ] do
        Assert.Equal(2, size)
    Assert.Equal(svd.LeftVectors.Rows, svd.RightVectors.Rows)

[<Fact>]
let SparseMatrix_FromItsEntries_SolvesLikeADenseOne () =
    let entries = [ struct (0, 0, 2.0); struct (0, 1, 1.0); struct (1, 0, 1.0); struct (1, 1, 2.0) ]
    let sparse = SparseMatrix<float>.Create(2, 2, entries)

    sameMatrix a (sparse.ToMatrix())
    sameMatrix a (sparse.Transpose().ToMatrix())
    same [| 4.0; 5.0 |] (sparse * vector [| 1.0; 2.0 |])
    same [| 2.0; 2.0 |] (sparse.Diagonal())
    same [| 1.0; 2.0 |] (SparseLu<float>.Factorize(sparse).Solve b)
    same [| 1.0; 2.0 |] (SparseCholesky<float>.Factorize(sparse).Solve b)
    Assert.Equal(log 3.0, SparseCholesky<float>.Factorize(sparse).LogDeterminant, 1e-12)
    Assert.Equal(1.0, sparse[0, 1])
    Assert.Equal(6.0, Seq.sum (seq { for struct (_, _, value) in sparse.Entries -> value }))

[<Fact>]
let BandedMatrix_WithOneOnEachSide_SolvesLikeADenseOne () =
    let banded = BandedMatrix<float>.Create(2, 1, 1, fun i j -> a[i, j])
    let empty = BandedMatrix<float>(size = 2, below = 1, above = 0)
    empty[1, 0] <- 7.0

    sameMatrix a (banded.ToMatrix())
    same [| 4.0; 5.0 |] (banded * vector [| 1.0; 2.0 |])
    same [| 1.0; 2.0 |] (BandedLu<float>.Factorize(banded).Solve b)
    Assert.Equal(7.0, empty[1, 0])
    Assert.Equal((2, 2, 1, 0), (empty.Rows, empty.Columns, empty.Below, empty.Above))

[<Fact>]
let IterativeSolvers_WithAFunctionForTheProduct_ComeToTheAnswer () =
    let answers =
        [ ConjugateGradient<float>(tolerance = 1e-12, maxIterations = 100).Solve((fun v -> a * v), b)
          Gmres<float>(1e-12, 100).Solve((fun v -> a * v), b, precondition = fun v -> v / 2.0) ]

    for answer in answers do
        same [| 1.0; 2.0 |] answer.X
        Assert.True answer.Converged
        Assert.InRange(answer.Iterations, 1, 2)
        Assert.InRange(answer.RelativeResidual, 0.0, 1e-12)

    let x, _, iterations, converged = LinearSolution<float>(vector b, 0.0, 3, true).Deconstruct()
    Assert.Equal((4.0, 3, true), (x[0], iterations, converged))

[<Fact>]
let Float32_InLinearAlgebra_WorksToo () =
    let single = Matrix<float32>.Create(2, 2, fun i j -> float32 a[i, j])
    let answer = Lu<float32>.Factorize(single).Solve(ReadOnlySpan [| 4.0f; 5.0f |])

    Assert.Equal(1.0f, answer[0], 1e-5f)
    Assert.Equal(2.0f, answer[1], 1e-5f)
