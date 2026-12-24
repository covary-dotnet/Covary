using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// Several proportions $p_i$ that add up to 1 and are not known exactly, such as how often each side of a loaded die
/// comes up. Their density is proportional to $\prod_i p_i^{\alpha_i - 1}$, for the parameters $\alpha_i$. From a
/// uniform prior, where all are equally likely, counts of 7, 3 and 5 give the posterior
/// $\mathrm{Dirichlet}(1 + 7, 1 + 3, 1 + 5)$.
/// </summary>
/// <remarks>
/// It is for the proportions of a <see cref="Multinomial"/> what a <see cref="Beta"/> is for that of a
/// <see cref="Binomial"/>. All of its covariances are negative, so it does not suit proportions that rise together.
/// </remarks>
public sealed class Dirichlet
{
    private readonly double[] _parameters;
    private readonly double _total;

    /// <param name="parameters">
    /// One for each share, above 0, and at least two. Often called $\alpha$. The larger their total, the closer the
    /// shares are to their means.
    /// </param>
    public Dirichlet(ReadOnlySpan<double> parameters)
    {
        if (parameters.Length < 2)
            throw new ArgumentException(
                $"At least two parameters are required, but got {parameters.Length}", nameof(parameters));
        CheckFinite(parameters, nameof(parameters));
        CheckPositive(parameters, nameof(parameters));

        _parameters = parameters.ToArray();
        _total = _parameters.Sum();
    }

    /// <summary>The mean of each proportion, $\alpha_i / \sum_j \alpha_j$.</summary>
    public Vector<double> Mean => Vector<double>.Create(_parameters.Length, i => _parameters[i] / _total);

    /// <summary>
    /// The variance of each proportion, and the covariance of each two. It is singular, because they have a fixed
    /// total.
    /// </summary>
    public Matrix<double> Covariance
    {
        get
        {
            // covariance_{i,j} = -mean_i * mean_j / (total + 1), and the variances are those of a Beta
            // each row adds up to 0, because a share cannot vary together with a total that is fixed
            var mean = Mean;

            return Matrix<double>.CreateSymmetric(_parameters.Length, (i, j) =>
                i == j ? Marginal(i).Variance : -mean[i] * mean[j] / (_total + 1));
        }
    }

    /// <summary>
    /// The distribution of one proportion on its own. For counts of 7, 3 and 5, <c>Marginal(0).Quantile(0.025)</c> and
    /// <c>Marginal(0).Quantile(0.975)</c> are the ends of a 95% credible interval for the first one.
    /// </summary>
    /// <param name="index">The position of the share, from 0.</param>
    public Beta Marginal(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, _parameters.Length);

        // put all the other shares together as one, and their parameters add up
        return new Beta(_parameters[index], _parameters.Where((_, i) => i != index).Sum());
    }

    /// <summary>
    /// The log of the density of all proportions but the last, which follows from them. For a proportion of 0 it is
    /// infinite if its parameter is below 1, and minus infinity if that is above 1. For both at once it is NaN.
    /// </summary>
    /// <param name="shares">One for each parameter, at least 0. They add up to 1, to within $10^{-8}$.</param>
    public double LogDensity(ReadOnlySpan<double> shares)
    {
        if (shares.Length != _parameters.Length)
            throw new ArgumentException(
                $"Expected {_parameters.Length} shares, but got {shares.Length}", nameof(shares));
        CheckFinite(shares, nameof(shares));
        CheckNotNegative(shares, nameof(shares));

        // shares are rounded, so allow 1e-8
        var sum = shares.ToArray().Sum();
        if (Math.Abs(sum - 1) > 1e-8)
            throw new ArgumentException($"shares must add up to 1, but they add up to {sum}", nameof(shares));

        // density = gamma(a_1 + a_2 + ...) * x_1^(a_1 - 1) / gamma(a_1) * x_2^(a_2 - 1) / gamma(a_2) * ...
        // for large parameters these do not fit in a double, so divide Gamma densities, as Multinomial does with
        // Poisson. If each share has a Gamma with the same rate, their total has one too, and all powers of the rate
        // and of e cancel: density = g_1(x_1) * g_2(x_2) * ... / g_total(1), where g_i is the density for shape a_i
        var logDensity = -new Gamma(_total, rate: _total).LogDensity(1);
        for (var i = 0; i < shares.Length; i++)
        {
            logDensity += new Gamma(_parameters[i], rate: _total).LogDensity(shares[i]);
        }

        return logDensity;
    }

    /// <summary>Draws all the shares, in the order of the parameters.</summary>
    public Vector<double> Sample(Random random)
    {
        // as in Beta, draw an amount for each share from gammas with the same rate, and divide by their total
        // for parameters near 0 all of them can round to 0, so work with logs, and make the largest amount 1
        double[] logs = [.. _parameters.Select(parameter => Gamma.LogSample(random, parameter))];
        var largest = logs.Max();
        var amounts = Vector<double>.Create(logs.Length, i => Math.Exp(logs[i] - largest));

        return amounts / amounts.ToArray().Sum();
    }
}
