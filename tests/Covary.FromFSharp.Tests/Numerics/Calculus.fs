module Covary.FromFSharp.Tests.Calculus

open System
open Xunit
open Covary.Numerics.Calculus
open Covary.Numerics.LinearAlgebra

let oneTwo = [| 1.0; 2.0 |]

// F# does not turn a number into a Dual or a Variable beside an operator, as C# does
let dual (value: float) = Dual.op_Implicit value
let number (value: float) = Variable.op_Implicit value

/// The derivatives of f at (1, 2), where f is written with Variable.
let gradient (f: VariableVector -> Variable) = Gradient.ByReverseMode(f, oneTwo).Gradient.ToArray()

[<Fact>]
let DerivativeAndIntegral_OfSimpleCurves_MatchTheRules () =
    Assert.Equal(1.0, Derivative.At(sin, 0.0, largestStep = 1.0), 1e-9)
    Assert.Equal(1.0 / 3.0, Integral.Between((fun x -> x * x), 0.0, 1.0), 1e-12)
    Assert.Equal(1.0, Integral.Between((fun x -> exp -x), 0.0, infinity), 1e-9)

/// Compares both parts, as two Duals with the same value are equal whatever their derivatives.
let same (value: float, derivative: float) (actual: Dual) =
    Assert.Equal(value, actual.Value, 1e-12)
    Assert.Equal(derivative, actual.Derivative, 1e-12)

[<Fact>]
let Dual_InAlgebra_FollowsTheRulesOfDerivatives () =
    let x = Dual(value = 3.0, derivative = 1.0)

    same (5.0, 1.0) (x + dual 2.0)
    same (1.0, 1.0) (x - dual 2.0)
    same (-3.0, -1.0) -x
    same (9.0, 6.0) (x * x)
    same (1.5, 0.5) (x / dual 2.0)
    Assert.True((x = dual 3.0))

[<Fact>]
let Dual_WithTheFunctionsOfFSharp_UsesItsOwn () =
    // sin, exp and the others of F# find the member of the same name
    let one, zero = Dual(1.0, 1.0), Dual(0.0, 1.0)

    same (0.0, 1.0) (sin zero)
    same (1.0, 0.0) (cos zero)
    same (0.0, 1.0) (tan zero)
    same (0.0, 1.0) (tanh zero)
    same (1.0, 1.0) (exp zero)
    same (0.0, 1.0) (log one)
    same (1.0, 0.5) (sqrt one)
    same (1.0, -1.0) (abs (Dual(-1.0, 1.0)))
    same (9.0, 6.0) (Dual(3.0, 1.0) ** dual 2.0)

[<Fact>]
let Dual_Compared_GoesByItsValue () =
    // max, min and < of F# need System.IComparable. These are the ones of C#
    let small, large = Dual(1.0, 1.0), Dual(2.0, 0.0)

    same (2.0, 0.0) (Dual.Max(small, large))
    same (1.0, 1.0) (Dual.Min(small, 2.0))
    Assert.True(Dual.op_LessThan(small, large))
    Assert.True(Dual.op_LessThanOrEqual(small, small))
    Assert.True(Dual.op_GreaterThan(large, small))
    Assert.True(Dual.op_GreaterThanOrEqual(large, large))

[<Fact>]
let Gradient_OfASquareAndAnExponential_MatchesTheRules () =
    // f(x, y) = x^2 + exp(y)
    let forward = Gradient.At((fun p -> p[0] * p[0] + exp p[1]), oneTwo)
    let backward = Gradient.ByReverseMode((fun p -> p[0] * p[0] + exp p[1]), oneTwo)

    for evaluation in [ forward; backward ] do
        Assert.Equal(1.0 + exp 2.0, evaluation.Value, 1e-12)
        Assert.Equal(2.0, evaluation.Gradient[0], 1e-12)
        Assert.Equal(exp 2.0, evaluation.Gradient[1], 1e-12)

[<Fact>]
let JacobianAndHessian_OfProducts_MatchTheRules () =
    // (x y, x + y), and then x^2 y
    let jacobian =
        Jacobian.At((fun p -> Vector<Dual>.From(ReadOnlySpan [| p[0] * p[1]; p[0] + p[1] |])), oneTwo)
    let hessian = Hessian.At((fun p -> p[0] * p[0] * p[1]), oneTwo, largestStep = 1.0)

    Assert.Equal(2.0, jacobian[0, 0], 1e-12)
    Assert.Equal(1.0, jacobian[1, 1], 1e-12)
    Assert.Equal(4.0, hessian[0, 0], 1e-6)
    Assert.Equal(2.0, hessian[0, 1], 1e-6)

[<Fact>]
let Evaluation_MadeByHand_KeepsItsValues () =
    let evaluation = Evaluation<float>(3.0, Vector<float>.From oneTwo)
    let value, slopes = evaluation.Deconstruct()

    Assert.Equal(3.0, value)
    Assert.Equal(2.0, slopes[1])

// y' = -y from 1, which is exp(-t). Its type says which overload it is for
let decay (_: float) (y: float) = -y

// a circle: x' = y and y' = -x
let turn (_: float) (p: Vector<float>) = Vector<float>.From(ReadOnlySpan [| p[1]; -p[0] |])

[<Fact>]
let DifferentialEquation_ForDecay_IsAnExponential () =
    // a range in F# is struct (from, to), as these methods have overloads
    let range = struct (0.0, 1.0)
    let paths =
        [ DifferentialEquation.Solve(decay, 1.0, range, steps = 100)
          DifferentialEquation.SolveAdaptively(decay, initial = 1.0, range = range, tolerance = 1e-9)
          DifferentialEquation.SolveStiff(decay, 1.0, range, 1e-9) ]

    for path in paths do
        Assert.Equal(exp -1.0, path.At 1.0, 1e-6)
        Assert.Equal(0.0, path.Times[0])
        Assert.Equal(1.0, path.Values[0])

[<Fact>]
let DifferentialEquation_ForACircle_ComesBack () =
    let start = [| 1.0; 0.0 |]
    let range = struct (0.0, 2.0 * Math.PI)
    let paths =
        [ DifferentialEquation.Solve(turn, start, range, steps = 200)
          DifferentialEquation.SolveAdaptively(turn, start, range, 1e-9)
          DifferentialEquation.SolveStiff(turn, start, range, 1e-7) ]

    for path in paths do
        Assert.Equal(1.0, (path.At(2.0 * Math.PI))[0], 1e-4)

[<Fact>]
let DifferentialEquation_UntilAHalf_EndsAtTheHalfLife () =
    let path = DifferentialEquation.SolveAdaptively(decay, 1.0, struct (0.0, 5.0), 1e-9, until = fun _ y -> y < 0.5)

    Assert.Equal(log 2.0, Array.last path.Times, 1e-6)

[<Fact>]
let BoundaryValues_ForAStraightLine_JoinTheTwoEnds () =
    // y'' = 0 with y(0) = 0 and y(1) = 2, so y = 2t
    let path =
        DifferentialEquation.SolveBoundaryValues(
            (fun _ p -> Vector<float>.From(ReadOnlySpan [| p[1]; 0.0 |])),
            (fun first last -> Vector<float>.From(ReadOnlySpan [| first[0]; last[0] - 2.0 |])),
            (fun _ -> Vector<float>.From(ReadOnlySpan [| 0.0; 1.0 |])),
            range = (0.0, 1.0),
            tolerance = 1e-8)

    Assert.Equal(1.0, (path.At 0.5)[0], 1e-6)

[<Fact>]
let Variable_InAlgebra_FollowsTheRulesOfDerivatives () =
    // at x = 1 and y = 2
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> p[0] + p[1]))
    Assert.Equal<float[]>([| 1.0; -1.0 |], gradient (fun p -> p[0] - p[1]))
    Assert.Equal<float[]>([| 2.0; 1.0 |], gradient (fun p -> p[0] * p[1]))
    Assert.Equal<float[]>([| 0.5; -0.25 |], gradient (fun p -> p[0] / p[1]))
    Assert.Equal<float[]>([| 0.0; -3.0 |], gradient (fun p -> -p[1] * number 3.0))

[<Fact>]
let Variable_WithTheFunctionsOfFSharp_UsesItsOwn () =
    let slope (f: Variable -> Variable) = (gradient (fun p -> f p[0]))[0]

    Assert.Equal(cos 1.0, slope sin, 1e-12)
    Assert.Equal(-(sin 1.0), slope cos, 1e-12)
    Assert.Equal(1.0 / cos 1.0 ** 2.0, slope tan, 1e-12)
    Assert.Equal(1.0 / cosh 1.0 ** 2.0, slope tanh, 1e-12)
    Assert.Equal(exp 1.0, slope exp, 1e-12)
    Assert.Equal(1.0, slope log, 1e-12)
    Assert.Equal(0.5, slope sqrt, 1e-12)
    Assert.Equal(1.0, slope abs, 1e-12)
    Assert.Equal(3.0, slope (fun x -> x ** 3.0), 1e-12)
    Assert.Equal(2.0, slope (fun x -> x.Map(fun d -> d * d)), 1e-12)

[<Fact>]
let Variable_Compared_GoesByItsValue () =
    Assert.Equal<float[]>([| 0.0; 1.0 |], gradient (fun p -> Variable.Max(p[0], p[1])))
    Assert.Equal<float[]>([| 1.0; 0.0 |], gradient (fun p -> Variable.Min(p[0], p[1])))
    gradient (fun p ->
        Assert.True(Variable.op_LessThan(p[0], p[1]))
        Assert.True(Variable.op_LessThanOrEqual(p[0], p[0]))
        Assert.True(Variable.op_GreaterThan(p[1], p[0]))
        Assert.True(Variable.op_GreaterThanOrEqual(p[1], p[1]))
        p[0])
    |> ignore

[<Fact>]
let Variable_WithAPlainVector_ActsOnEveryEntry () =
    // each is a sum over the entries of v = (1, 2), with x = 1
    let v = Vector<float>.From oneTwo
    let slope (f: Variable -> VariableVector) = (gradient (fun p -> (f p[0]).Sum()))[0]

    Assert.Equal(2.0, slope (fun x -> x + v))
    Assert.Equal(2.0, slope (fun x -> v + x))
    Assert.Equal(2.0, slope (fun x -> x - v))
    Assert.Equal(-2.0, slope (fun x -> v - x))
    Assert.Equal(3.0, slope (fun x -> x * v))
    Assert.Equal(3.0, slope (fun x -> v * x))
    Assert.Equal(-3.0, slope (fun x -> v / x))

[<Fact>]
let Variable_WithAPlainMatrix_ActsOnEveryEntry () =
    let a = Matrix<float>.Identity 2
    let slope (f: Variable -> VariableMatrix) = (gradient (fun p -> (f p[0]).Sum()))[0]

    Assert.Equal(2.0, slope (fun x -> x * a))
    Assert.Equal(2.0, slope (fun x -> a * x))
    Assert.Equal(-2.0, slope (fun x -> a / x))

[<Fact>]
let VariableVector_InAlgebra_ActsOnEveryEntry () =
    let v = Vector<float>.From oneTwo
    let three = number 3.0

    // a plain Vector becomes a constant by itself where a method wants a VariableVector
    Assert.Equal<float[]>([| 1.0; 2.0 |], gradient (fun p -> p.Dot v))
    Assert.Equal<float[]>([| 1.0; 2.0 |], gradient (fun p -> p.PointwiseMultiply(v).Sum()))
    Assert.Equal<float[]>([| 2.0; 2.0 |], gradient (fun p -> (p + p).Sum()))
    Assert.Equal<float[]>([| 0.0; 0.0 |], gradient (fun p -> (p - p).Sum()))
    Assert.Equal<float[]>([| -1.0; -1.0 |], gradient (fun p -> (-p).Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (three + p).Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (p + three).Sum()))
    Assert.Equal<float[]>([| -1.0; -1.0 |], gradient (fun p -> (three - p).Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (p - three).Sum()))
    Assert.Equal<float[]>([| 3.0; 3.0 |], gradient (fun p -> (three * p).Sum()))
    Assert.Equal<float[]>([| 3.0; 3.0 |], gradient (fun p -> (p * three).Sum()))
    Assert.Equal<float[]>([| 0.5; 0.5 |], gradient (fun p -> (p / number 2.0).Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (Matrix<float>.Identity 2 * p).Sum()))

[<Fact>]
let VariableVector_TakenApart_KeepsItsDerivatives () =
    Assert.Equal<float[]>([| 0.0; 1.0 |], gradient (fun p -> p[Range(1, 2)].Sum()))
    Assert.Equal<float[]>([| 0.0; 2.0 |], gradient (fun p -> p.At(ReadOnlySpan [| 1; 1 |]).Sum()))
    Assert.Equal<float[]>([| 2.0; 4.0 |], gradient (fun p -> p.Map(fun d -> d * d).Sum()))
    Assert.Equal<float[]>([| 0.0; 1.0 |], gradient (fun p -> p.Map(fun d i -> d * dual (float i)).Sum()))
    gradient (fun p ->
        Assert.Equal(2, p.Length)
        p.Sum())
    |> ignore

[<Fact>]
let VariableMatrix_InAlgebra_FollowsTheRulesOfMatrices () =
    let identity = VariableMatrix.op_Implicit (Matrix<float>.Identity 2)
    let ones = VariableVector.op_Implicit (Vector<float>.Create(2, fun _ -> 1.0))
    let two = number 2.0

    // the column (x, y), and x twice on a diagonal
    let column (p: VariableVector) = p.ToMatrix(2, 1)
    let diagonal (p: VariableVector) = identity * p[0]

    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (identity * column p).Sum()))
    Assert.Equal<float[]>([| 2.0; 2.0 |], gradient (fun p -> (column p + column p).Sum()))
    Assert.Equal<float[]>([| 0.0; 0.0 |], gradient (fun p -> (column p - column p).Sum()))
    Assert.Equal<float[]>([| -1.0; -1.0 |], gradient (fun p -> (-(column p)).Sum()))
    Assert.Equal<float[]>([| 2.0; 2.0 |], gradient (fun p -> (two * column p).Sum()))
    Assert.Equal<float[]>([| 2.0; 2.0 |], gradient (fun p -> (column p * two).Sum()))
    Assert.Equal<float[]>([| 0.5; 0.5 |], gradient (fun p -> (column p / two).Sum()))
    Assert.Equal<float[]>([| 2.0; 0.0 |], gradient (fun p -> (diagonal p * ones).Sum()))
    Assert.Equal<float[]>([| 2.0; 0.0 |], gradient (fun p -> (diagonal p).Trace()))
    Assert.Equal<float[]>([| 2.0; 0.0 |], gradient (fun p -> (diagonal p).Diagonal().Sum()))

[<Fact>]
let VariableMatrix_Rebuilt_KeepsItsDerivatives () =
    let column (p: VariableVector) = VariableMatrix.FromColumns(ReadOnlySpan [| p |])

    gradient (fun p ->
        Assert.Equal(2, (column p).Rows)
        Assert.Equal(1, (column p).Columns)
        p.Sum())
    |> ignore
    Assert.Equal<float[]>([| 0.0; 2.0 |], gradient (fun p -> (column p).At(ReadOnlySpan [| 1; 1 |]).Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (column p).Transpose().Sum()))
    Assert.Equal<float[]>([| 1.0; 1.0 |], gradient (fun p -> (column p).ColumnSums().Sum()))
    Assert.Equal<float[]>([| 2.0; 4.0 |], gradient (fun p -> (column p).Map(fun d -> d * d).Sum()))
    Assert.Equal<float[]>([| 2.0; 4.0 |], gradient (fun p -> (column p).PointwiseMultiply(column p).Sum()))
    Assert.Equal<float[]>([| 3.0; 3.0 |], gradient (fun p -> (p.ToMatrix(1, 2).AddToRows p).Sum() + p.Sum()))

[<Fact>]
let VariableMatrix_AsACovariance_PassesDerivativesBack () =
    // the matrix ((x, 0), (0, x)) has the log determinant 2 log(x), and L = sqrt(x) I
    let covariance (p: VariableVector) =
        VariableMatrix.CreateSymmetric(2, p, fun settings i j -> if i = j then settings[0] else dual 0.0)
    let ones = VariableVector.op_Implicit (Vector<float>.Create(2, fun _ -> 1.0))
    let identity = VariableMatrix.op_Implicit (Matrix<float>.Identity 2)

    Assert.Equal(2.0, (gradient (fun p -> (covariance p).Cholesky().LogDeterminant))[0], 1e-12)
    Assert.Equal(1.0, (gradient (fun p -> (covariance p).Cholesky().Lower.Sum()))[0], 1e-12)
    Assert.Equal(-2.0, (gradient (fun p -> (covariance p).Cholesky().Solve(ones).Sum()))[0], 1e-12) // 2 / x
    Assert.Equal(-1.0, (gradient (fun p -> (covariance p).Cholesky().SolveLower(identity).Sum()))[0], 1e-12)
    Assert.Equal<float[]>([| 2.0; 2.0 |], gradient (fun p -> ((covariance p).AddToDiagonal p[1]).Trace()))

[<Fact>]
let VariableMatrix_OfDistancesAndATriangle_MatchesByHand () =
    // two points at 0 and 3 on a line, where the column counts x times: the distances add up to 2 * 9x
    let points = VariableMatrix.op_Implicit (Matrix<float>.Create(2, 1, fun i _ -> 3.0 * float i))
    let distances (p: VariableVector) = VariableMatrix.SquaredDistances(points, points, p[Range(0, 1)])

    Assert.Equal<float[]>([| 18.0; 0.0 |], gradient (fun p -> (distances p).Sum()))

    let ones = [| 1.0; 1.0; 1.0 |]
    Assert.Equal(3.0, Gradient.ByReverseMode((fun p -> p.ToLowerTriangle(2).Sum()), ones).Value)
