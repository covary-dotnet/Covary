using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckTimeSeries()
    {
        const string Area = "Time series";
        const string Models =
            "Ten models with one to four states, 40 steps and made-up readings. In the hardest ones the variance of " +
            "the start is up to 100,000,000 times that of a reading. A mean is compared with the largest one of its " +
            "state.";
        AccuracyCheck CompareWithMpmath(string what, string note, IReadOnlyList<AccuracyCase> cases) =>
            new(Area, what, ManyDigits, "mpmath, 80 digits", MpmathUrl, cases) { Note = note };

        var models = Use("time-series/kalman.txt", lines => ReadBlocks(lines).Select(ReadModel).ToList());
        Expect(10, models.Count, "models");

        yield return CompareWithMpmath(
            "Kalman filter: means, variances and log likelihood", Models, [.. models.Select(CheckFilter)]);
        yield return CompareWithMpmath(
            "Kalman smoother: means and variances",
            $"{Models} Where the start is very unsure and later readings settle it, the usual formula takes small " +
            "variances as the difference of huge ones. In two of the models, rounding can leave no digit of them.",
            [.. models.Select(CheckSmoother)]);
        yield return CompareWithMpmath(
            "Exponential smoothing: forecasts",
            "Twelve series of 12 to 100 values, with and without a trend and a season. The largest error of the next " +
            "8 to 24 values counts. A search finds the weights, and near the best ones the likelihood is flat, which " +
            "costs digits.",
            CheckForecasts());
    }

    private static AccuracyCase CheckFilter(KalmanModel model)
    {
        var likelihood = 0.0;
        var states = AskStates($"{nameof(KalmanFilter)}.{nameof(KalmanFilter.Update)} of {model.Name}", () =>
        {
            var filter = new KalmanFilter(model.Start, model.StartCovariance);
            List<(Vector<double>, Matrix<double>)> states = [];
            for (var step = 0; step < model.Readings.Length; step++)
            {
                if (step > 0) filter.Predict(model.Transition, model.TransitionNoise);
                if (!double.IsNaN(model.Readings[step][0]))
                    filter.Update(model.Readings[step], model.Observation, model.ObservationNoise);
                states.Add((filter.Mean, filter.Covariance));
            }

            likelihood = filter.LogLikelihood;
            return states;
        });

        var digits = CountLowest([likelihood], ExpectWhole(model.File["log likelihood"]));
        return new AccuracyCase(model.Name, Math.Min(digits, CountStates("filter", states, model)));
    }

    private static AccuracyCase CheckSmoother(KalmanModel model)
    {
        var states = AskStates($"{nameof(KalmanSmoother)}.{nameof(KalmanSmoother.Smooth)} of {model.Name}", () =>
        {
            var smoother = new KalmanSmoother(model.Start, model.StartCovariance);
            for (var step = 0; step < model.Readings.Length; step++)
            {
                if (step > 0) smoother.Predict(model.Transition, model.TransitionNoise);
                if (!double.IsNaN(model.Readings[step][0]))
                    smoother.Update(model.Readings[step], model.Observation, model.ObservationNoise);
            }

            return [.. smoother.Smooth().Select(state => (state.Mean, state.Covariance))];
        });

        return new AccuracyCase(model.Name, CountStates("smoother", states, model));
    }

    /// <summary>The mean and the variance of each state, at every step.</summary>
    private static (double[] Means, double[] Variances)[] AskStates(
        string problem, Func<IReadOnlyList<(Vector<double> Mean, Matrix<double> Covariance)>> covary)
    {
        IReadOnlyList<(Vector<double> Mean, Matrix<double> Covariance)> steps = [];
        Ask(problem, () =>
        {
            steps = covary();
            return [.. steps.SelectMany(step => step.Mean.ToArray().Concat(step.Covariance.Diagonal().ToArray()))];
        });

        return
        [
            .. Enumerable.Range(0, steps[0].Mean.Length).Select(state => (
                steps.Select(step => step.Mean[state]).ToArray(),
                steps.Select(step => step.Covariance[state, state]).ToArray())),
        ];
    }

    /// <summary>
    /// The digits of the worst state. A mean can pass 0, so its error is a share of the largest one over all steps. A
    /// variance cannot, so each is compared with its own answer.
    /// </summary>
    private static double CountStates(string kind, (double[] Means, double[] Variances)[] states, KalmanModel model) =>
        states.Select((state, i) =>
        {
            // a speed that starts at 0 is still exactly 0 after the first position
            var means = ExpectWholeOrZero(model.File[$"{kind}, means of state {i + 1}"]);
            var variances = ExpectWhole(model.File[$"{kind}, variances of state {i + 1}"]);

            return Math.Min(AgreeingDigits.CountTogether(state.Means, means), CountLowest(state.Variances, variances));
        }).Min();

    private List<AccuracyCase> CheckForecasts() => Use("time-series/smoothing.txt", lines =>
    {
        var series = ReadBlocks(lines);
        Expect(12, series.Count, "series");

        return series.Select(file =>
        {
            var name = string.Join(" ", file["name"]);
            var (y, period, trend) = (ReadNumbers(file["y"]), int.Parse(file["period"][0]), file["trend"][0] == "yes");
            var references = ExpectWhole(file["forecasts"]);

            return new AccuracyCase(name, AgreeingDigits.CountTogether(
                Ask($"{nameof(ExponentialSmoothing)}.{nameof(ExponentialSmoothing.Predict)} of {name}", () =>
                {
                    var fit = period == 1
                        ? ExponentialSmoothing.Fit(y, trend)
                        : ExponentialSmoothing.Fit(y, period, trend);
                    return [.. Enumerable.Range(1, references.Length).Select(fit.Predict)];
                }),
                references));
        }).ToList();
    });

    private static KalmanModel ReadModel(Dictionary<string, string[]> file)
    {
        var start = ReadNumbers(file["start"]);
        Matrix<double> Read(string part, int columns) =>
            Matrix<double>.From(ReadNumbers(file[part]).Chunk(columns).ToArray());
        var observation = Read("observation", start.Length);
        var readings = ReadNumbers(file["readings"]).Chunk(observation.Rows).ToArray();
        Expect(40, readings.Length, "steps");

        return new KalmanModel(
            string.Join(" ", file["name"]),
            file,
            Read("transition", start.Length),
            Read("transition noise", start.Length),
            observation,
            Read("observation noise", observation.Rows),
            start,
            Read("start covariance", start.Length),
            readings);
    }

    /// <param name="Readings">One for each step, and NaN where there is none.</param>
    private sealed record KalmanModel(
        string Name,
        Dictionary<string, string[]> File,
        Matrix<double> Transition,
        Matrix<double> TransitionNoise,
        Matrix<double> Observation,
        Matrix<double> ObservationNoise,
        double[] Start,
        Matrix<double> StartCovariance,
        double[][] Readings);
}
