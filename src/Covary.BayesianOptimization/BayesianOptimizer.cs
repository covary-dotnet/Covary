using Covary.GaussianProcesses;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Sampling;

namespace Covary.BayesianOptimization;

/// <summary>
/// Looks for the best inputs of an experiment in few tries, for when each try is slow or costly. Suggest says what to
/// try next, you run it, and Observe takes the score.
/// </summary>
/// <remarks>
/// It suits 1 to about 6 inputs that can take any value in a range, and up to about 200 tries. The same Random seed and
/// the same scores give the same suggestions.
/// <para>
/// The model is a Gaussian process with an Rbf kernel and a length scale for each input. Training starts from length
/// scales of 1/8, 1/2 and 3/2 of each range, and a prior favours 1/2, with noise of a tenth of the spread of the
/// scores. The first tries, two more than there are inputs, are spread evenly. After that Suggest looks at 1,000
/// points, and climbs from the best three and from the best try to the largest expected improvement.
/// </para>
/// </remarks>
public sealed class BayesianOptimizer
{
    // enough points to land near most hills of the expected improvement
    private const int Candidates = 1000;

    // the hills to climb. The highest of the candidates is not always on the highest hill
    private const int Climbs = 3;

    private readonly double[] _lower;
    private readonly double[] _upper;
    private readonly Goal _goal;
    private readonly Random _random;
    private readonly Matrix<double> _firstTries;

    private readonly List<Trial> _trials = [];
    private readonly List<Vector<double>> _failures = [];

    // both are worked out when needed, and forgotten after each new result
    private ScoreModel? _model;
    private Suggestion? _suggestion;

    /// <summary>Each input $i$ can be anything from <c>lower[i]</c> to <c>upper[i]</c>, in its own units.</summary>
    public BayesianOptimizer(ReadOnlySpan<double> lower, ReadOnlySpan<double> upper, Goal goal, Random random)
    {
        CheckBox(lower, upper);
        if (!Enum.IsDefined(goal))
            throw new ArgumentOutOfRangeException(nameof(goal), goal, "goal must be Maximize or Minimize");
        ArgumentNullException.ThrowIfNull(random);

        _lower = [.. lower];
        _upper = [.. upper];
        _goal = goal;
        _random = random;

        // enough to see roughly how the score varies. Every later try is chosen with the help of the ones before it
        _firstTries = HaltonSequence.Sample(random, count: lower.Length + 2, dimensions: lower.Length);
    }

    /// <summary>
    /// What to try next. It stays the same until a result comes in. It can repeat a point, because the model allows for
    /// noise. If your scores have none, try a point of your own instead, or stop once ExpectedImprovement is small.
    /// </summary>
    public Vector<double> Suggest() => Next.X[..];

    /// <summary>
    /// How much better than the best so far Suggest expects its point to be, in the units of the score. Stop when that
    /// is too little for you. It is null for the first tries, which are spread evenly, and until two scores differ.
    /// </summary>
    /// <remarks>
    /// This is the average gain, where a worse score counts as 0. The best so far is that of the model, so a noisy
    /// score that was lucky does not count in full. A small gain does not prove that the best is found: the model can
    /// miss a narrow peak between the tries, and the gain can grow again after the next score. With noisy scores it
    /// falls slowly, so limit the number of tries too.
    /// </remarks>
    public double? ExpectedImprovement => Next.ExpectedImprovement;

    /// <summary>Records the score of a try, whether it was suggested or your own choice.</summary>
    public void Observe(ReadOnlySpan<double> x, double score)
    {
        CheckPoint(x);

        // the model needs the spread of the scores, and the square of a larger one can overflow
        if (!(Math.Abs(score) <= 1e150))
            throw new ArgumentOutOfRangeException(
                nameof(score), score,
                "score must be from -1e150 to 1e150. Use ObserveFailure for a try that gave no useful score");

        _trials.Add(new Trial(Vector<double>.From(x), score));
        ForgetModel();
    }

    /// <summary>
    /// Records a try that its inputs made fail, such as a simulation that crashes there. It counts as the worst score
    /// so far, so the search moves away from it.
    /// </summary>
    /// <remarks>If it failed by chance, such as in a power cut, do not report it, and Suggest gives it again.</remarks>
    public void ObserveFailure(ReadOnlySpan<double> x)
    {
        CheckPoint(x);

        _failures.Add(Vector<double>.From(x));
        ForgetModel();
    }

    /// <summary>The try with the best score so far. If scores are noisy, part of a very good one is luck.</summary>
    /// <exception cref="InvalidOperationException">There is no score yet.</exception>
    public Trial Best
    {
        get
        {
            if (_trials.Count == 0) throw new InvalidOperationException("There is no score yet");

            var best = _trials.MaxBy(trial => HigherIsBetter(trial.Score))!;

            return best with { X = best.X[..] };
        }
    }

    /// <summary>
    /// The score to expect at a point, and how unsure that is, not including the noise of a try. A failure counts as
    /// the worst score so far, so near one this is no forecast.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no two different scores yet.</exception>
    public Prediction Predict(ReadOnlySpan<double> x)
    {
        CheckPoint(x);

        // equal scores say nothing about how much scores vary, and one alone says no more
        if (_trials.Count < 2 || Model.IsFlat)
            throw new InvalidOperationException("At least two different scores are needed for a prediction");

        var prediction = Model.Predict(ToUnit(x));

        return prediction with { Mean = HigherIsBetter(prediction.Mean) };
    }

    private Suggestion Next => _suggestion ??= ChooseNext();

    private Suggestion ChooseNext()
    {
        // a model needs something to learn from, so the first tries are spread over the whole box
        var tries = _trials.Count + _failures.Count;

        return tries < _firstTries.Rows
            ? new Suggestion(FromUnit(_firstTries.Row(tries)), ExpectedImprovement: null)
            : MostPromising();
    }

    /// <summary>The point where the model expects the largest improvement on the best so far.</summary>
    private Suggestion MostPromising()
    {
        // the model gives a mean and an uncertainty at every point. A point is worth trying if its mean is high, or if
        // it is so uncertain that it could be high. The expected improvement weighs the two against each other
        var model = Model;

        // a noisy score can be the best by luck, so take the highest mean at the points tried, not the highest score
        var bestPoint = _trials.Select(trial => trial.X).Concat(_failures)
            .Select(x => ToUnit(x))
            .MaxBy(x => model.Predict(x).Mean)!;
        var best = model.Predict(bestPoint).Mean;

        double LogImprovement(ReadOnlySpan<double> x) => Improvement.LogExpected(model.Predict(x), best);

        // it can have many hills. Asking the model is cheap, so ask at many points and climb from the highest few
        var inputs = _lower.Length;
        var points = HaltonSequence.Sample(_random, Candidates, dimensions: inputs);
        var starts = Enumerable.Range(0, Candidates)
            .Select(i => points.Row(i).ToArray())
            .OrderByDescending(x => LogImprovement(x))
            .Take(Climbs)
            .Append(bestPoint);

        // the optimiser goes down, so turn the hills upside down
        var (zeros, ones) = (new double[inputs], Enumerable.Repeat(1.0, inputs).ToArray());
        var climber = new LimitedMemoryBfgs<double>(tolerance: 1e-3, maxIterations: 50);

        var highest = starts
            .Select(start => climber.Minimize(x => -LogImprovement(x), start, lower: zeros, upper: ones))
            .MinBy(top => top.Value)!;

        return new Suggestion(FromUnit(highest.Position), model.IsFlat ? null : Math.Exp(-highest.Value));
    }

    private ScoreModel Model => _model ??= TrainModel();

    private ScoreModel TrainModel()
    {
        // when every try has failed they are all equal, and any number will do
        double[] scores = [.. _trials.Select(trial => HigherIsBetter(trial.Score))];
        var worst = scores.DefaultIfEmpty(0).Min();

        return ScoreModel.Train(
            [.. _trials.Select(trial => ToUnit(trial.X)), .. _failures.Select(x => ToUnit(x))],
            [.. scores, .. _failures.Select(_ => worst)]);
    }

    private void ForgetModel()
    {
        _model = null;
        _suggestion = null;
    }

    /// <summary>Flips the sign when low scores are good, so the search always goes up. Twice gives it back.</summary>
    private double HigherIsBetter(double score) => _goal == Goal.Maximize ? score : -score;

    // every input runs from 0 to 1 inside, so 100 degrees and 50 minutes can both be the whole range
    private double[] ToUnit(ReadOnlySpan<double> x)
    {
        var unit = new double[x.Length];
        for (var i = 0; i < unit.Length; i++)
        {
            unit[i] = (x[i] - _lower[i]) / (_upper[i] - _lower[i]);
        }

        return unit;
    }

    // Lerp gives exactly lower at 0 and exactly upper at 1, so a suggestion on the edge is never outside the box
    private Vector<double> FromUnit(ReadOnlySpan<double> unit) =>
        [.. unit.ToArray().Select((u, i) => double.Lerp(_lower[i], _upper[i], u))];

    private static void CheckBox(ReadOnlySpan<double> lower, ReadOnlySpan<double> upper)
    {
        if (lower.Length == 0) throw new ArgumentException("At least one input is required", nameof(lower));
        if (lower.Length != upper.Length)
            throw new ArgumentException(
                $"lower has {lower.Length} inputs, but upper has {upper.Length}", nameof(upper));

        for (var i = 0; i < lower.Length; i++)
        {
            if (!double.IsFinite(lower[i]))
                throw new ArgumentException($"lower[{i}] is {lower[i]}, but must be finite", nameof(lower));
            if (!double.IsFinite(upper[i]) || upper[i] <= lower[i])
                throw new ArgumentException(
                    $"upper[{i}] is {upper[i]}, but must be finite and above lower[{i}], which is {lower[i]}",
                    nameof(upper));
            if (!double.IsFinite(upper[i] - lower[i]))
                throw new ArgumentException(
                    $"upper[{i}] - lower[{i}] is too large for a double. Use a larger unit", nameof(upper));
        }
    }

    private void CheckPoint(ReadOnlySpan<double> x)
    {
        if (x.Length != _lower.Length)
            throw new ArgumentException($"x has {x.Length} inputs, but the box has {_lower.Length}", nameof(x));

        for (var i = 0; i < x.Length; i++)
        {
            if (!(x[i] >= _lower[i] && x[i] <= _upper[i]))
                throw new ArgumentException(
                    $"x[{i}] is {x[i]}, but must be from {_lower[i]} to {_upper[i]}", nameof(x));
        }
    }

    private sealed record Suggestion(Vector<double> X, double? ExpectedImprovement);
}
