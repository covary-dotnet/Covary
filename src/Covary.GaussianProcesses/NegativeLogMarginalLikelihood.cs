using Covary.Numerics;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses;

internal sealed class NegativeLogMarginalLikelihood
{
    private readonly GaussianProcess _model;
    private readonly Matrix<double> _x;
    private readonly double[] _y;
    private readonly Vector<double> _residuals;
    private readonly double[]? _standardErrors;
    private bool? _startFits;

    public NegativeLogMarginalLikelihood(
        GaussianProcess model, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors = null)
    {
        model.CheckObservations(x, y, standardErrors);

        // a kernel must accept its own settings. Later, a refusal only means that a step was too long, so a mistake in
        // the kernel would look like settings that cannot be fitted
        model.WithLogSettings(model.LogSettings);

        _model = model;
        _x = x.Copy();
        _y = [.. y];
        _residuals = model.Residuals(x, y); // no setting changes the mean, so once is enough
        _standardErrors = standardErrors;
    }

    public Evaluation<double> Evaluate(Vector<double> logSettings)
    {
        // a step that is too long can reach settings that no model can be fitted with, and NaN tells the optimiser so
        // Bfgs then tries a shorter step, and the others stop with NumericalFailure
        if (ModelWith(logSettings) is not { } model ||
            !model.TryFit(_x, _y, _residuals, _standardErrors, out var posterior))
            return new Evaluation<double>(double.NaN, Vector<double>.Create(logSettings.Length, _ => double.NaN));

        // Fit refuses settings where rounding would decide the curve, so a search from a start that it accepts must not
        // end there. A search from any other start may pass through them, as it can still find its way out
        var refusal = posterior.Noise.WhyRefused(_residuals, _y, posterior.Alpha);
        _startFits ??= refusal is null;
        if (refusal is not null && _startFits.Value) throw new CalculationException(refusal);

        return new Evaluation<double>(-posterior.LogMarginalLikelihood, -posterior.ScoreGradient());
    }

    /// <summary>The model with these settings, or null if one overflowed or rounded to 0 and was refused.</summary>
    private GaussianProcess? ModelWith(Vector<double> logSettings)
    {
        try
        {
            return _model.WithLogSettings(logSettings);
        }
        catch (ArgumentOutOfRangeException)
        {
            return null;
        }
    }
}
