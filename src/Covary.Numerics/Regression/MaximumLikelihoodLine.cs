using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// The line = Intercept + Slopes[0] * x0 + Slopes[1] * x1 + ... that makes the values y the most likely, where each y
/// has a probability that depends on the line at its point. A curve turns the line into that probability, or a mean.
/// This is a generalised linear model, and the curve is the inverse of its link.
/// </summary>
internal sealed class MaximumLikelihoodLine
{
    // the constant and then the slopes, for inputs measured from their means
    private readonly Vector<double> _meanX;
    private readonly Vector<double> _coefficients;

    // the inputs, with each point multiplied by the root of its weight at this line
    private readonly Qr<double> _weighted;

    private MaximumLikelihoodLine(Vector<double> meanX, Vector<double> coefficients, Qr<double> weighted)
    {
        _meanX = meanX;
        _coefficients = coefficients;
        _weighted = weighted;

        Slopes = coefficients[1..];
        Intercept = coefficients[0] - Slopes.Dot(meanX);
    }

    public double Intercept { get; }
    public Vector<double> Slopes { get; }

    /// <summary>
    /// Newton's method, which solves a weighted least squares in each step (iteratively reweighted least squares). It
    /// gives null if an input separates the points, so that no line is the most likely, and says which one.
    /// </summary>
    /// <param name="x">One row for each point and one column for each input, which must be independent.</param>
    /// <param name="y">One value for each point.</param>
    /// <param name="start">The line to start from, the same at every point.</param>
    /// <param name="logLikelihood">
    /// The log of the probability of one y, for the line at its point. At an infinite line where y cannot happen, it is
    /// minus infinity or NaN.
    /// </param>
    /// <param name="derivatives">
    /// How that changes with the line: the residual is its first derivative, and -weight the second.
    /// </param>
    /// <param name="separating">The input that separates the points, or -1.</param>
    public static MaximumLikelihoodLine? TryFit<T>(
        Matrix<double> x,
        T[] y,
        double start,
        Func<double, T, double> logLikelihood,
        Func<double, T, (double Residual, double Weight)> derivatives,
        out int separating)
    {
        // measured from their means, large inputs such as timestamps keep their digits
        var meanX = Vector<double>.Create(x.Columns, j => x.Column(j).AsSpan().Mean());
        var design = Matrix<double>.Create(
            x.Rows, x.Columns + 1, (i, j) => j == 0 ? 1 : x[i, j - 1] - meanX[j - 1]);
        var coefficients = Vector<double>.Create(design.Columns, j => j == 0 ? start : 0);

        // samples that are hard but have an answer need up to about 30 steps
        for (var step = 0; step < 100; step++)
        {
            // if the line at a point moves by m, the log likelihood there grows by about
            //   residual * m - weight * m^2 / 2 = -weight / 2 * (residual / weight - m)^2 + a constant
            // so the best moves make sum_i(weight_i * (residual_i / weight_i - m_i)^2) smallest: weighted least squares
            // multiply each row by root(weight), and it is a plain one
            // for a count of 6 where the mean is 4, residual = 2 and weight = 4, so m = 0.5 and the mean becomes 6.6
            var line = design * coefficients;
            var points = DerivativesAt(line);
            var roots = RootsOfWeights(points);
            if (Qr<double>.TryFactorize(design.ScaleRows(roots), out _) is not { } qr) break;

            var move = qr.SolveOnce(Vector<double>.Create(y.Length, i => points[i].Residual / roots[i]));
            var moves = design * move;
            var change = moves.AsSpan().ToArray().Max(Math.Abs);

            // each step about squares the error, so after this one it is far below 1e-5
            if (change < 1e-5)
            {
                // the standard errors need the weights at the answer, and not those of one step before it
                var answer = coefficients + move;
                var weighted = design.ScaleRows(RootsOfWeights(DerivativesAt(design * answer)));
                if (Qr<double>.TryFactorize(weighted, out _) is not { } atAnswer) break;

                separating = -1;
                return new MaximumLikelihoodLine(meanX, answer, atAnswer);
            }

            if (CanRepeatForEver(moves, change))
            {
                separating = InputThatMoves(design, move);
                return null;
            }

            // the parabola is only close to the log likelihood near here, so halve a step that overshoots and makes y
            // less likely. By 1e-12 of it that may be only rounding
            var length = 1.0;
            var before = y.Select((value, i) => logLikelihood(line[i], value)).ToArray();
            var least = before.Sum() - 1e-12 * before.Sum(Math.Abs);
            while (y.Select((value, i) => logLikelihood(line[i] + length * moves[i], value)).Sum() < least) length /= 2;

            coefficients += length * move;
        }

        throw new CalculationException(
            "No answer was found. Two inputs may be almost equal, or one value very far from the others");

        (double Residual, double Weight)[] DerivativesAt(Vector<double> line) =>
            [.. y.Select((value, i) => derivatives(line[i], value))];

        // where the curve is sure, residual and weight both round to 0. The floor avoids 0 / 0, and the point has no
        // say
        static Vector<double> RootsOfWeights((double Residual, double Weight)[] points) =>
            Vector<double>.Create(points.Length, i => Math.Sqrt(Math.Max(points[i].Weight, 1e-300)));

        bool CanRepeatForEver(Vector<double> moves, double change)
        {
            // repeated for ever, a move takes the line at a point to infinity or minus infinity. The log likelihood
            // bends down everywhere, so if it is finite even at that end, it never falls on the way. If that holds at
            // every point, each repeat makes y more likely, and no line is the most likely
            for (var i = 0; i < y.Length; i++)
            {
                var isOnlyRounding = Math.Abs(moves[i]) <= 1e-12 * change;
                var end = moves[i] > 0 ? double.PositiveInfinity : double.NegativeInfinity;
                if (!isOnlyRounding && !double.IsFinite(logLikelihood(end, y[i]))) return false;
            }

            return true;
        }
    }

    /// <summary>The line at a point with one value for each input.</summary>
    public double At(ReadOnlySpan<double> x) => _coefficients.Dot(FromMean(x));

    // ----- how sure we are of the line, if the variance of each y is its weight ------

    public double StandardErrorAt(ReadOnlySpan<double> x) => Math.Sqrt(_weighted.Leverage(FromMean(x)));

    public double StandardErrorOfSlope(int input)
    {
        CheckInput(input, Slopes.Length);

        var onlyThisSlope = Vector<double>.Create(_coefficients.Length, j => j == input + 1 ? 1 : 0);

        return Math.Sqrt(_weighted.Leverage(onlyThisSlope));
    }

    /// <summary>A row like those of the design: a one for the constant, and then the inputs from their means.</summary>
    private Vector<double> FromMean(ReadOnlySpan<double> x)
    {
        CheckInputCount(x, _meanX.Length);
        CheckFinite(x, nameof(x));

        return Vector<double>.Concat(Vector<double>.From([1]), Vector<double>.From(x) - _meanX);
    }

    /// <summary>The input that moves the line most over its own spread.</summary>
    private static int InputThatMoves(Matrix<double> design, Vector<double> move) =>
        Enumerable.Range(0, design.Columns - 1)
            .MaxBy(j => Math.Abs(move[j + 1]) * design.Column(j + 1).AsSpan().SampleStandardDeviation());
}
