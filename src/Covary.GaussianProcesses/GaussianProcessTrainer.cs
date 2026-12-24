using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses;

/// <summary>
/// Chooses the kernel settings (hyperparameters) $\theta$ and the noise variance $\sigma^2$ of a GaussianProcess, by
/// maximising the log marginal likelihood $\log p(y \mid X, \theta, \sigma^2)$.
/// </summary>
/// <remarks>
/// Start from the scale of the data: length scales of 1/50, 1/10 and 1/2 of the range of $x$, the variance of $y$, and
/// a tenth of that as noise. A periodic kernel needs a start within a few percent of its period. If every length scale
/// is far from right, the observations look unrelated, and training can stay there and still converge.
/// <para>
/// For new observations, begin with new starts and not with a trained model. Its noise can be almost 0, and training
/// can stay there.
/// </para>
/// </remarks>
/// <param name="optimizer">What searches for the best settings, such as Bfgs.</param>
public sealed class GaussianProcessTrainer(
    IGradientOptimizer<double> optimizer)
{
    /// <summary>
    /// Trains from each starting model and keeps the result with the highest log marginal likelihood, even if it did
    /// not converge. Training can stop at a local maximum, so several starts are safer than one. A start that fails
    /// numerically is left out.
    /// </summary>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, or the mean of one is not finite at an observation.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// A start was trained with standard errors, and these observations have none.
    /// </exception>
    public TrainingResult Train(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, params ReadOnlySpan<GaussianProcess> starts) =>
        Train(Matrix<double>.FromColumns(x.ToArray()), y, starts);

    /// <summary>The same for several inputs. Each row of $x$ is one observation, and each column an input.</summary>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, or the mean of one is not finite at an observation.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// A start was trained with standard errors, and these observations have none.
    /// </exception>
    public TrainingResult Train(
        Matrix<double> x, ReadOnlySpan<double> y, params ReadOnlySpan<GaussianProcess> starts) =>
        TrainFromEach(starts, x, y, standardErrors: null);

    /// <summary>
    /// Trains on observations that are not equally sure. The noise variance is then what comes on top of their errors,
    /// and training always looks for some. If the errors are right, it finds almost none.
    /// </summary>
    /// <param name="x">Where each observation was made.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="standardErrors">The standard error of each $y$, in the units of $y$, and not its variance.</param>
    /// <param name="starts">The starting models, as for observations without errors.</param>
    /// <remarks>The trained model remembers that it had errors, and throws if you fit it without any.</remarks>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, or the mean of one is not finite at an observation.
    /// </exception>
    public TrainingResult Train(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> standardErrors,
        params ReadOnlySpan<GaussianProcess> starts) =>
        Train(Matrix<double>.FromColumns(x.ToArray()), y, standardErrors, starts);

    /// <summary>The same for several inputs. Each row of $x$ is one observation, and each column an input.</summary>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, or the mean of one is not finite at an observation.
    /// </exception>
    public TrainingResult Train(
        Matrix<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> standardErrors,
        params ReadOnlySpan<GaussianProcess> starts)
    {
        ObservationNoise.CheckStandardErrors(standardErrors, y);

        return TrainFromEach(starts, x, y, standardErrors.ToArray());
    }

    private TrainingResult TrainFromEach(
        ReadOnlySpan<GaussianProcess> starts, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        if (starts.Length == 0) throw new ArgumentException("At least one starting model is required", nameof(starts));
        CheckStarts(starts, x, y, standardErrors);

        // the log marginal likelihood can have several local maxima, such as a wavy curve with little noise and a flat
        // curve with much. The optimiser usually climbs to one nearby, so try each start and keep the highest score
        TrainingResult? best = null;
        CalculationException? problem = null;
        foreach (var start in starts)
        {
            try
            {
                if (TryTrain(start, x, y, standardErrors) is not { } result) continue;

                // a score is right wherever the run stopped, so one that did not converge can still win
                if (best is null || result.Posterior.LogMarginalLikelihood > best.Posterior.LogMarginalLikelihood)
                    best = result;
            }
            catch (CalculationException exception)
            {
                problem = exception; // such as a run that stopped early, with almost no noise for noisy observations
            }
        }

        return best ?? throw new CalculationException("Training failed from every start. " + (problem?.Message ??
            "The log marginal likelihood or its gradient was not finite. Start with a larger noise variance, or use " +
            "a smaller learning rate if the optimiser has one"), problem);
    }

    /// <summary>Checks every start first, so a long run is not lost to a mistake in a later one.</summary>
    private static void CheckStarts(
        ReadOnlySpan<GaussianProcess> starts, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        for (var i = 0; i < starts.Length; i++)
        {
            if (starts[i].NoiseVariance == 0)
                throw new ArgumentException(
                    $"starts[{i}] has a noise variance of 0, which has no log. Training needs noise, so start from a " +
                    "tenth of the variance of y", nameof(starts));

            starts[i].CheckObservations(x, y, standardErrors);
        }
    }

    /// <summary>Trains from one start, or returns null if the optimiser failed numerically.</summary>
    private TrainingResult? TryTrain(
        GaussianProcess start, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        var objective = new NegativeLogMarginalLikelihood(start, x, y, standardErrors);

        var result = optimizer.Minimize(objective.Evaluate, start.LogSettings);

        if (result.Reason == TerminationReason.NumericalFailure) return null;

        var trainedModel = start.WithLogSettings(result.Position);
        trainedModel.NeedsStandardErrors = standardErrors is not null;

        return new TrainingResult(trainedModel, trainedModel.Condition(x, y, standardErrors), result);
    }
}
