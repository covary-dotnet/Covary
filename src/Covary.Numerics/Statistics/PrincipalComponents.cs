using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// Principal component analysis: the directions in which the rows of a table vary the most, each orthogonal to the
/// ones before it. A few of them often hold most of the variance, so many columns become two or three to plot.
/// </summary>
public sealed class PrincipalComponents
{
    private readonly Vector<double> _means;
    private readonly Vector<double> _scales;
    private readonly Matrix<double> _directions;

    private PrincipalComponents(
        Vector<double> means, Vector<double> scales, Matrix<double> directions, Vector<double> proportionOfVariance)
    {
        _means = means;
        _scales = scales;
        _directions = directions;
        ProportionOfVariance = proportionOfVariance;

        // a copy, because the caller may change it
        Directions = directions.Copy();
    }

    /// <summary>
    /// One column for each component, of length 1, with an entry for each column of the table. R calls them the
    /// rotation or the loadings.
    /// </summary>
    /// <remarks>
    /// A direction and its opposite are equally good, so the sign is chosen to make the largest entry positive, or the
    /// first of them if several are within 1%. If two components have the same variance, their directions are one pair
    /// of many. If a component has none, its direction means nothing.
    /// </remarks>
    public Matrix<double> Directions { get; }

    /// <summary>The proportion of the variance along each direction, from the largest down. They add up to 1.</summary>
    public Vector<double> ProportionOfVariance { get; }

    /// <summary>
    /// Finds the components of a table with a row for each observation and a column for each measurement. It finds as
    /// many components as there are rows or columns, whichever is fewer. A column that never changes counts for nothing
    /// in the components that have variance, also for new rows.
    /// </summary>
    /// <param name="x">The table.</param>
    /// <param name="standardize">
    /// True divides each column by its sample standard deviation, so that all count equally. Use false only if every
    /// column has the same units: a length has 100 times the variance in millimetres that it has in centimetres, and
    /// the column with the largest numbers would decide the first direction.
    /// </param>
    /// <exception cref="CalculationException">
    /// The rows are all the same, so there is no variance. A column counts as constant if its standard deviation is at
    /// most $10^{-15}$ of its mean.
    /// </exception>
    public static PrincipalComponents Fit(Matrix<double> x, bool standardize)
    {
        if (x.Rows < 2) throw new ArgumentException($"At least two rows are required, but got {x.Rows}", nameof(x));
        CheckFinite(x, nameof(x));

        var columns = Enumerable.Range(0, x.Columns).Select(j => x.Column(j).ToArray()).ToArray();
        if (columns.All(column => Rounding.IsOnlyRounding(column.SampleStandardDeviation(), column.Mean())))
            throw new CalculationException("The rows are all the same, so there is no direction in which they vary");

        // a column that never changes gets a scale of 1. It becomes 0, and so does its entry in every direction with
        // variance
        var scalings = columns.Select(column => Scaling.Fit(column)).ToArray();
        var means = Vector<double>.Create(x.Columns, j => scalings[j].Offset);
        var scales = Vector<double>.Create(x.Columns, j => standardize ? scalings[j].Scale : 1);

        // for rows z measured from their mean, the variance along a direction v of length 1 is
        // sum_i((z_i . v)^2) / (n - 1) = |Z * v|^2 / (n - 1). The singular values of Z are the largest lengths |Z * v|
        // that orthogonal directions can have, and the columns of V are those directions
        //
        // textbooks take the eigenvectors of the covariance matrix, Z^T * Z / (n - 1), which are the same directions
        // but that squares the values, and a double then loses one that is under 1e-8 of the largest
        var svd = Svd<double>.Factorize(MeasureFromMean(x, means, scales));

        // a variance is value^2 / (n - 1), and the n - 1 cancels in a share
        var squares = svd.Values.PointwiseMultiply(svd.Values);

        return new PrincipalComponents(means, scales, svd.RightVectors, squares / svd.Values.SquaredNorm);
    }

    /// <summary>
    /// The rows in the new coordinates: entry $(i, k)$ says how far row $i$ is from the mean along direction $k$. It
    /// also takes new rows, and measures them from the mean of the fitted table.
    /// </summary>
    /// <param name="x">Rows with the same columns as the fitted table.</param>
    /// <param name="components">How many to keep, such as 2 for a plot.</param>
    public Matrix<double> Scores(Matrix<double> x, int components)
    {
        if (x.Columns != _means.Length)
            throw new ArgumentException($"Expected {_means.Length} columns, but got {x.Columns}", nameof(x));
        CheckFinite(x, nameof(x));
        if (components < 1 || components > _directions.Columns)
            throw new ArgumentOutOfRangeException(
                nameof(components), components, $"components must be from 1 to {_directions.Columns}");

        return MeasureFromMean(x, _means, _scales) * FirstDirections(components);
    }

    /// <summary>
    /// Goes back from scores to rows in the original units. All the components give the fitted rows themselves, and the
    /// first few give an approximation.
    /// </summary>
    public Matrix<double> Reconstruct(Matrix<double> scores)
    {
        if (scores.Columns < 1 || scores.Columns > _directions.Columns)
            throw new ArgumentException(
                $"Expected 1 to {_directions.Columns} columns, but got {scores.Columns}", nameof(scores));
        CheckFinite(scores, nameof(scores));

        // walk from the mean, scores[i, k] along each direction k
        var rows = scores * FirstDirections(scores.Columns).Transpose();

        return Matrix<double>.Create(rows.Rows, rows.Columns, (i, j) => rows[i, j] * _scales[j] + _means[j]);
    }

    private static Matrix<double> MeasureFromMean(Matrix<double> x, Vector<double> means, Vector<double> scales) =>
        Matrix<double>.Create(x.Rows, x.Columns, (i, j) => (x[i, j] - means[j]) / scales[j]);

    private Matrix<double> FirstDirections(int count) =>
        Matrix<double>.Create(_directions.Rows, count, (i, k) => _directions[i, k]);
}
