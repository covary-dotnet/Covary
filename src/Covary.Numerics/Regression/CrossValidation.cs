using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// Shows how well a model predicts points that it has not seen, by hiding some of them from the fit. This is k-fold
/// cross-validation, and it works for any model.
/// </summary>
public static class CrossValidation
{
    /// <summary>
    /// Predicts each point from a fit to the points outside its fold, for a model with one input. The points are
    /// shuffled into folds of equal size, or one apart, and the model is fitted once for each fold.
    /// </summary>
    /// <inheritdoc cref="Predict{T}(Matrix{double}, ReadOnlySpan{T}, int, Random,
    /// Func{Matrix{double}, T[], Func{ReadOnlySpan{double}, double}})" />
    public static double[] Predict<T>(
        ReadOnlySpan<double> x,
        ReadOnlySpan<T> y,
        int folds,
        Random random,
        Func<double[], T[], Func<double, double>> fit)
    {
        CheckFinite(x, nameof(x));

        return Predict(Matrix<double>.FromColumns(x.ToArray()), y, folds, random, WithOneInput(fit));
    }

    /// <summary>
    /// Predicts each point of a model with one input, and never splits a group, such as the readings of one patient.
    /// </summary>
    /// <inheritdoc cref="Predict{T}(Matrix{double}, ReadOnlySpan{T}, ReadOnlySpan{string}, int, Random,
    /// Func{Matrix{double}, T[], Func{ReadOnlySpan{double}, double}})" />
    public static double[] Predict<T>(
        ReadOnlySpan<double> x,
        ReadOnlySpan<T> y,
        ReadOnlySpan<string> groups,
        int folds,
        Random random,
        Func<double[], T[], Func<double, double>> fit)
    {
        CheckFinite(x, nameof(x));

        return Predict(Matrix<double>.FromColumns(x.ToArray()), y, groups, folds, random, WithOneInput(fit));
    }

    /// <summary>
    /// Predicts each point from a fit to the points outside its fold. The points are shuffled into folds of equal size,
    /// or one apart, and the model is fitted once for each fold.
    /// </summary>
    /// <param name="x">Where each point was measured. In a matrix, a row is a point and a column is an input.</param>
    /// <param name="y">
    /// What was measured there, in the same order as $x$. If it is a Vector, or whole numbers in brackets such as
    /// <c>[1, 2]</c> for a model that takes doubles, write <c>Predict&lt;double&gt;</c>.
    /// </param>
    /// <param name="folds">Often 5 or 10. With as many as there are points, each is left out alone.</param>
    /// <param name="random">
    /// The same seed gives the same folds. To compare models on equal terms, pass a <c>new Random(1)</c> for each.
    /// </param>
    /// <param name="fit">
    /// Fits the model to the points it is given, and returns the function that predicts a new one, such as
    /// <c>(x, y) => LinearRegression.Fit(x, y).Predict</c>.
    /// </param>
    /// <returns>A prediction for each $y$, in the same order.</returns>
    /// <remarks>
    /// Whatever learns from the points belongs inside fit, such as <see cref="Statistics.Scaling"/> or a choice of
    /// inputs. Done before, it has seen the points that are left out, and the errors look too small.
    /// <para>
    /// A forecast must not be fitted to the future. To test one, predict <c>values[i]</c> for each $i$ in a loop,
    /// with <c>ExponentialSmoothing.Fit(values[..i]).Predict(1)</c>.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The fit throws one of these or an ArgumentException without the points of a fold, such as when too few are left.
    /// Or a prediction is not finite.
    /// </exception>
    public static double[] Predict<T>(
        Matrix<double> x,
        ReadOnlySpan<T> y,
        int folds,
        Random random,
        Func<Matrix<double>, T[], Func<ReadOnlySpan<double>, double>> fit)
    {
        CheckArguments(x, y, random, fit);
        CheckFolds(folds, x.Rows, "points");

        int[][] rowsAlone = [.. Enumerable.Range(0, x.Rows).Select(i => new[] { i })];

        return PredictFolds(x, y.ToArray(), DealIntoFolds(rowsAlone, folds, random), fit);
    }

    /// <summary>
    /// Predicts each point from a fit to the points outside its fold, and never splits a group, such as the readings of
    /// one patient. So it shows how well the model predicts a new group.
    /// </summary>
    /// <param name="x">Where each point was measured. In a matrix, a row is a point and a column is an input.</param>
    /// <param name="y">
    /// What was measured there, in the same order as $x$. If it is a Vector, or whole numbers in brackets such as
    /// <c>[1, 2]</c> for a model that takes doubles, write <c>Predict&lt;double&gt;</c>.
    /// </param>
    /// <param name="groups">The name of the group of each point.</param>
    /// <param name="folds">Often 5 or 10. With as many as there are groups, each is left out alone.</param>
    /// <param name="random">
    /// The same seed gives the same folds. Only groups of the same size can change places, so if all sizes differ,
    /// every seed gives the same folds.
    /// </param>
    /// <param name="fit">Fits the model to the points it is given, and returns the function that predicts one.</param>
    /// <returns>A prediction for each $y$, in the same order.</returns>
    /// <remarks>
    /// The groups are shuffled, and then go into the folds from the largest to the smallest, each to the fold with the
    /// fewest points so far.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The fit throws one of these or an ArgumentException without the points of a fold, such as when too few are left.
    /// Or a prediction is not finite.
    /// </exception>
    public static double[] Predict<T>(
        Matrix<double> x,
        ReadOnlySpan<T> y,
        ReadOnlySpan<string> groups,
        int folds,
        Random random,
        Func<Matrix<double>, T[], Func<ReadOnlySpan<double>, double>> fit)
    {
        CheckArguments(x, y, random, fit);
        int[][] rowsOfGroups = [.. RowsOfGroups(groups, y).Values];
        CheckFolds(folds, rowsOfGroups.Length, "groups");

        return PredictFolds(x, y.ToArray(), DealIntoFolds(rowsOfGroups, folds, random), fit);
    }

    private static double[] PredictFolds<T>(
        Matrix<double> x, T[] y, int[] foldOf, Func<Matrix<double>, T[], Func<ReadOnlySpan<double>, double>> fit)
    {
        var predictions = new double[y.Length];
        foreach (var fold in foldOf.Distinct())
        {
            int[] seen = [.. Enumerable.Range(0, y.Length).Where(i => foldOf[i] != fold)];
            var predict = FitTo(seen);

            for (var i = 0; i < y.Length; i++)
            {
                if (foldOf[i] != fold) continue;

                predictions[i] = predict(x.Row(i));
                if (!double.IsFinite(predictions[i]))
                    throw new CalculationException(
                        $"The prediction for point {i} is {predictions[i]}, but must be finite");
            }
        }

        return predictions;

        Func<ReadOnlySpan<double>, double> FitTo(int[] seen)
        {
            var seenX = Matrix<double>.Create(seen.Length, x.Columns, (i, j) => x[seen[i], j]);
            try
            {
                return fit(seenX, [.. seen.Select(i => y[i])]);
            }
            catch (Exception error) when (error is CalculationException or ArgumentException)
            {
                // an input that is 1 only for a rare category can be 0 at every point that is left, so what is wrong
                // with these points need not be wrong with all of them
                throw new CalculationException(
                    $"The fit failed on {seen.Length} of the {y.Length} points, without those of one fold: " +
                    error.Message, error);
            }
        }
    }

    /// <summary>The fold of each row, from the rows that have to stay together.</summary>
    private static int[] DealIntoFolds(int[][] together, int folds, Random random)
    {
        random.Shuffle(together);

        // groups of 5, 4, 3, 3 and 3 points make folds of 5 + 3 and 4 + 3 + 3. The largest go first, because the
        // small ones can still even out what they leave. Groups of one size keep their shuffled order in this sort
        var foldOf = new int[together.Sum(rows => rows.Length)];
        var sizes = new int[folds];
        foreach (var rows in together.OrderByDescending(rows => rows.Length))
        {
            var smallest = Array.IndexOf(sizes, sizes.Min());
            sizes[smallest] += rows.Length;
            foreach (var row in rows) foldOf[row] = smallest;
        }

        return foldOf;
    }

    private static void CheckArguments<T>(
        Matrix<double> x,
        ReadOnlySpan<T> y,
        Random random,
        Func<Matrix<double>, T[], Func<ReadOnlySpan<double>, double>> fit)
    {
        CheckSameCount(x, y);
        CheckFinite(x, nameof(x));

        // the fit would count the points it is given, and so name the wrong one
        if (y.ToArray() is double[] values) CheckFinite(values, nameof(y));
        ArgumentNullException.ThrowIfNull(random);
        ArgumentNullException.ThrowIfNull(fit);
    }

    private static void CheckFolds(int folds, int count, string what)
    {
        if (folds < 2 || folds > count)
            throw new ArgumentOutOfRangeException(
                nameof(folds), folds, $"folds must be at least 2, and at most the number of {what}, which is {count}");
    }

    /// <summary>The same model for a matrix with one column.</summary>
    private static Func<Matrix<double>, T[], Func<ReadOnlySpan<double>, double>> WithOneInput<T>(
        Func<double[], T[], Func<double, double>> fit)
    {
        ArgumentNullException.ThrowIfNull(fit);

        return (x, y) =>
        {
            var predict = fit(x.Column(0).ToArray(), y);

            return point => predict(point[0]);
        };
    }
}
