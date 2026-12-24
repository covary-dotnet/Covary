using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Sampling;

/// <summary>
/// What a chain learns from its first steps, which are then thrown away: the shape of the density, and how long its
/// steps should be.
/// </summary>
/// <remarks>
/// A chain that went on learning would depend on its whole past, and is then not sure to give the right distribution.
/// </remarks>
internal sealed class WarmUp
{
    private const int ShortestStretch = 100;

    private readonly int _shapeSteps;
    private readonly double _acceptanceGoal;
    private readonly double _gain;
    private readonly double _usualLogSize;
    private readonly double _stepsForOneDraw;

    private double _logSize;

    private readonly List<Vector<double>> _stretch = [];
    private int _stretchesLeft;
    private int _steps;
    private int _stepsWithShape;

    /// <param name="firstSteps">How far to move each unknown at first.</param>
    /// <param name="steps">How many steps there are to learn from.</param>
    /// <param name="acceptanceGoal">The share of steps to accept.</param>
    /// <param name="usualSize">A size to begin with, once the shape is known.</param>
    /// <param name="stepsForOneDraw">How many steps of the chain tell about as much as one independent draw.</param>
    public WarmUp(
        Vector<double> firstSteps, int steps, double acceptanceGoal, double usualSize, double stepsForOneDraw)
    {
        var n = firstSteps.Length;
        Shape = Matrix<double>.Create(n, n, (i, j) => i == j ? firstSteps[i] : 0);

        _shapeSteps = steps * 3 / 4;

        // the stretches end at an eighth, a quarter, a half and all of these steps, and so on from the shortest
        while (_shapeSteps >> (_stretchesLeft + 1) >= ShortestStretch) _stretchesLeft++;

        _acceptanceGoal = acceptanceGoal;

        // close to 1 the acceptance hardly changes with the size, so above 0.95 learn faster, or the size stays too
        // long. With a gain above 3, a few steps that fail could leave it far too short
        _gain = Math.Clamp((1 - 0.95) / (1 - acceptanceGoal), 1, 3);

        _stepsForOneDraw = stepsForOneDraw;
        _usualLogSize = Math.Log(usualSize);
        _logSize = _usualLogSize;
    }

    /// <summary>The lower triangle L of the covariance L * L^T.</summary>
    public Matrix<double> Shape { get; private set; }

    /// <summary>How long a step should be, where 1 is a standard deviation.</summary>
    public double StepSize => Math.Exp(_logSize);

    /// <summary>Learns from one step of the warm-up: where the chain is now, and how likely it was to move.</summary>
    public void Learn(Vector<double> position, double acceptance)
    {
        _steps++;
        _stepsWithShape++;

        // too many accepted means that the steps are too short, so make them longer, by less and less (Robbins-Monro)
        _logSize += _gain * (acceptance - _acceptanceGoal) / Math.Pow(_stepsWithShape, 0.6);

        // the last quarter of the warm-up only learns the size
        if (_steps > _shapeSteps) return;

        _stretch.Add(position);
        if (_steps == _shapeSteps >> _stretchesLeft) LearnShape();
    }

    /// <summary>Takes the covariance of the last stretch, and begins one that is as long as all before it.</summary>
    private void LearnShape()
    {
        // each stretch has a better shape than the one before, so it tells more, and the one before is forgotten
        // a covariance without factors, as when an unknown never moved, leaves the shape as it is
        if (Cholesky<double>.TryFactorize(Covariance(_stretch), out var cholesky))
        {
            Shape = cholesky.Lower;
            _logSize = _usualLogSize;
            _stepsWithShape = 0;
        }

        _stretch.Clear();
        _stretchesLeft--;
    }

    private Matrix<double> Covariance(List<Vector<double>> path)
    {
        var (count, n) = (path.Count, path[0].Length);
        var mean = Vector<double>.Create(n, i => path.Average(position => position[i]));
        var covariance = Matrix<double>.CreateSymmetric(
            n, (i, j) => path.Sum(position => (position[i] - mean[i]) * (position[j] - mean[j])) / (count - 1));

        // a short stretch shows correlations that are only chance, so shrink them: by half if it tells as much as one
        // independent draw for each unknown. A long one stays as it is, because -0.99 in place of a true -0.99999 is
        // another shape
        var oneForEach = _stepsForOneDraw * n;
        if (count > 20 * oneForEach) return covariance;
        var trust = count / (count + oneForEach);

        return Matrix<double>.CreateSymmetric(n, (i, j) => i == j ? covariance[i, i] : trust * covariance[i, j]);
    }
}
