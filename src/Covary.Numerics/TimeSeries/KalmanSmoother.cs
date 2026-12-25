using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixOperations;

namespace Covary.Numerics.TimeSeries;

/// <summary>
/// The Rauch-Tung-Striebel smoother: finds where something was at every step, once all readings are in. Call Predict
/// and Update as for a KalmanFilter, and Smooth at the end.
/// </summary>
/// <remarks>
/// A KalmanFilter uses only the readings so far, but a later one tells about the past too: a car that is far ahead now
/// was probably faster before. This keeps every step in memory, so to follow something live, use KalmanFilter.
/// KalmanSmoother takes matrices only, so for rules that are not linear there is only KalmanFilter.
/// <para>
/// With no noise at all and a vague start, thousands of readings can put the first states far off, without a sign. A
/// tiny noise for the last value of the state prevents that.
/// </para>
/// </remarks>
public sealed class KalmanSmoother
{
    // a double has few digits left below this. The variance of a value that halves at each step gets there
    private const double SmallestVariance = 1e-300;

    private readonly KalmanFilter _filter;
    private readonly List<Step> _steps = [];

    /// <inheritdoc cref="KalmanFilter(ReadOnlySpan{double}, Matrix{double})" />
    public KalmanSmoother(ReadOnlySpan<double> mean, Matrix<double> covariance)
    {
        _filter = new KalmanFilter(mean, covariance);
    }

    /// <inheritdoc cref="KalmanFilter.Predict(Matrix{double}, Matrix{double})" />
    public void Predict(Matrix<double> transition, Matrix<double> noise)
    {
        var (mean, covariance) = (_filter.Mean, _filter.Covariance);
        _filter.Predict(transition, noise);

        _steps.Add(new Step(
            mean, covariance, transition.Copy(), noise.Copy(), _filter.Mean, _filter.Covariance));
    }

    /// <inheritdoc cref="KalmanFilter.Update(ReadOnlySpan{double}, Matrix{double}, Matrix{double})" />
    public void Update(ReadOnlySpan<double> reading, Matrix<double> observation, Matrix<double> noise) =>
        _filter.Update(reading, observation, noise);

    /// <summary>
    /// The state at the start, and then after each call of Predict, from all readings before and after it.
    /// </summary>
    public SmoothedState[] Smooth()
    {
        // the last state has no later readings, so the filter is right about it. Go back from there
        var states = new SmoothedState[_steps.Count + 1];
        states[^1] = new SmoothedState(_filter.Mean, _filter.Covariance);

        for (var t = _steps.Count - 1; t >= 0; t--)
        {
            // if the next state is now thought to be further on than expected, this one was too, by a share of that:
            // the gain, Cov(this, next) / Var(next)
            // a value of 1.5 with a variance of 0.5, and a step with one of 1, give 1.5 with one of 1.5. If the next
            // is then found to be 4.2, this one was 1.5 + 0.5 / 1.5 * (4.2 - 1.5) = 2.4
            var step = _steps[t];
            var (next, nextCovariance) = states[t + 1];
            var gain = Gain(step);
            var mean = step.Mean + gain * (next - step.NextMean);

            // with x the error of the filter here, the next state is F * x + noise from where it was expected. So the
            // guess gain * next is off by (I - gain * F) * x - gain * noise, and by gain * (the error left in next)
            // these are independent, so their variances add up. As in Joseph's form, no variance is subtracted
            var kept = Matrix<double>.Identity(mean.Length) - gain * step.Transition;
            var covariance = kept * step.Covariance * kept.Transpose()
                + gain * (step.Noise + nextCovariance) * gain.Transpose();

            states[t] = new SmoothedState(mean, Symmetric(covariance));
        }

        return states;
    }

    /// <summary>With next = F * this + noise, it is Cov(this, next) * Var(next)^-1 = P * F^T * Var(next)^-1.</summary>
    private static Matrix<double> Gain(Step step)
    {
        // solve gain * Var(next) = P * F^T, which is Var(next) * gain^T = F * P
        var (covariance, transition) = (step.Covariance, step.Transition);
        var gain = Solve(step.NextCovariance, transition * covariance).Transpose();

        // the readings after a vague start can pin it down so well that the rounding error of the gain shows. Put the
        // gain into P * F^T - gain * (F * P * F^T + noise), which should be 0, and solve again for what it misses
        var kept = Matrix<double>.Identity(gain.Rows) - gain * transition;
        var missed = kept * covariance * transition.Transpose() - gain * step.Noise;

        return gain + Solve(step.NextCovariance, missed.Transpose()).Transpose();
    }

    /// <summary>Solves covariance * X = right, also if some values are certain or decided by others.</summary>
    private static Matrix<double> Solve(Matrix<double> covariance, Matrix<double> right)
    {
        // the values can have different units, and their correlations have none
        var scales = Vector<double>.Create(covariance.Rows, i =>
            covariance[i, i] > SmallestVariance ? 1 / Math.Sqrt(covariance[i, i]) : 0);
        var svd = Svd<double>.Factorize(covariance.ScaleRows(scales).Transpose().ScaleRows(scales));

        // with correlations = U * S * V^T, X = V * S^-1 * U^T * right. Where S is 0, the next state was certain, and
        // seeing it tells nothing. Work from the right, because S^-1 can be huge, and is only used on what U^T leaves
        var inverses = Vector<double>.Create(covariance.Rows, k => k < svd.Rank ? 1 / svd.Values[k] : 0);
        var solved = (svd.LeftVectors.Transpose() * right.ScaleRows(scales)).ScaleRows(inverses);

        return (svd.RightVectors * solved).ScaleRows(scales);
    }

    /// <summary>A state from the readings up to it, the way to the next, and what was then expected.</summary>
    private sealed record Step(
        Vector<double> Mean,
        Matrix<double> Covariance,
        Matrix<double> Transition,
        Matrix<double> Noise,
        Vector<double> NextMean,
        Matrix<double> NextCovariance);
}
