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
/// <para>
/// Training does not change the prior mean, which is 0 if none is given. If the average of $y$ is far from it, training
/// can give a useless curve and still converge. Temperatures of 290 K with a standard deviation of 5 K are 58 of those
/// deviations from 0: with an Rbf kernel, that spoiled a third of our trials with 10 observations of a smooth curve,
/// and a tenth with 30. Up to 5 deviations it spoiled none. <c>new ConstantMean(y.Mean())</c> avoids it.
/// </para>
/// </remarks>
/// <param name="optimizer">What searches for the best settings, such as Bfgs.</param>
public sealed class GaussianProcessTrainer(
    IGradientOptimizer<double> optimizer)
{
    /// <summary>
    /// Trains from each starting model and keeps the result with the lowest Optimization.Value, even if it did not
    /// converge. That is the highest log marginal likelihood, unless the optimiser adds a term of its own, such as a
    /// prior. Training can stop at a local maximum, so several starts are safer than one. A start that fails
    /// numerically is left out, and Starts of the result says why.
    /// </summary>
    /// <remarks>
    /// Each step fits all observations, so the time grows with the cube of their number, but only with the number for a
    /// Matern kernel of one input. The score grows with them too, so for many, give the optimiser a tolerance of about
    /// 1e-5 for each 1,000.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, the mean of one is not finite at an observation, or its kernel is not symmetric,
    /// by more than $1.5 \cdot 10^{-8}$ of its variance.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// A start was trained with standard errors, and these observations have none.
    /// </exception>
    public TrainingResult Train(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, params ReadOnlySpan<GaussianProcess> starts) =>
        Train(Matrix<double>.FromColumns(x.ToArray()), y, starts);

    /// <summary>The same for several inputs. Each row of $x$ is one observation, and each column an input.</summary>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, the mean of one is not finite at an observation, or its kernel is not symmetric,
    /// by more than $1.5 \cdot 10^{-8}$ of its variance.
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
    /// Every start failed numerically, the mean of one is not finite at an observation, or its kernel is not symmetric,
    /// by more than $1.5 \cdot 10^{-8}$ of its variance.
    /// </exception>
    public TrainingResult Train(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> standardErrors,
        params ReadOnlySpan<GaussianProcess> starts) =>
        Train(Matrix<double>.FromColumns(x.ToArray()), y, standardErrors, starts);

    /// <summary>The same for several inputs. Each row of $x$ is one observation, and each column an input.</summary>
    /// <exception cref="CalculationException">
    /// Every start failed numerically, the mean of one is not finite at an observation, or its kernel is not symmetric,
    /// by more than $1.5 \cdot 10^{-8}$ of its variance.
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
        // curve with much. The optimiser usually climbs to one nearby, so try each start and keep the best
        TrainingResult? best = null;
        CalculationException? problem = null;
        var outcomes = new TrainingStart[starts.Length];
        for (var i = 0; i < starts.Length; i++)
        {
            try
            {
                var (model, posterior, optimization) = TrainFrom(starts[i], x, y, standardErrors);
                outcomes[i] = new TrainingStart(optimization, Failure: null);

                // compare what each run minimised: -log(likelihood), and any prior that the optimiser added to it
                // the value is right wherever the run stopped, so one that did not converge can still win
                if (best is null || optimization.Value < best.Optimization.Value)
                    best = new TrainingResult(model, posterior, optimization, outcomes, BestStart: i);
            }
            catch (CalculationException exception)
            {
                outcomes[i] = new TrainingStart(Optimization: null, exception.Message);
                problem = exception;
            }
        }

        return best ?? throw new CalculationException(
            $"Training failed from every start. {problem!.Message}", problem);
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
            starts[i].Residuals(x, y); // throws if the mean is not finite
            starts[i].CheckKernelIsSymmetric(x);
        }
    }

    private (GaussianProcess Model, Posterior Posterior, OptimizationResult<double> Optimization) TrainFrom(
        GaussianProcess start, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        var objective = new NegativeLogMarginalLikelihood(start, x, y, standardErrors);

        var result = optimizer.Minimize(objective.Evaluate, start.LogSettings);

        // an optimiser may not report a value of NaN as a failure, and nothing is lower than NaN
        if (result.Reason == TerminationReason.NumericalFailure || !double.IsFinite(result.Value))
            throw new CalculationException(
                "The log marginal likelihood or its gradient was not finite. Start with a larger noise variance, or " +
                "use a smaller learning rate if the optimiser has one");

        var trainedModel = start.WithLogSettings(result.Position, requiresStandardErrors: standardErrors is not null);

        // this throws too, such as after a run that stopped early, with almost no noise for noisy observations
        var posterior = trainedModel.Condition(x, y, standardErrors);

        return (trainedModel, posterior, result);
    }
}
