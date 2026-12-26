using Covary.Numerics.LinearAlgebra;
using static Covary.GaussianProcesses.StateMatrix;

namespace Covary.GaussianProcesses;

/// <summary>
/// The same posterior as CholeskyPosterior, for Matern kernels along one input. A Kalman filter goes through the
/// observations in the order of x, and a smoother goes back, so the time grows with their number and not with its cube.
/// </summary>
internal sealed class StateSpacePosterior : Posterior
{
    private readonly StateSpace _curve;
    private readonly int _input;

    // the observations from left to right, and which of the caller's each one is
    private readonly double[] _x;
    private readonly int[] _order;

    // the way to each observation from the one before it
    private readonly (StateMatrix F, StateMatrix Q)[] _steps;

    // the state at each observation, from those before it alone, and with the observation itself
    private readonly State[] _before;
    private readonly State[] _after;

    // what each observation and all after it say about the state there
    private readonly Evidence[] _evidence;

    private readonly double[] _inverseDiagonal;

    /// <summary>The distribution of the state of the curve at some x.</summary>
    private readonly record struct State(StateMatrix Mean, StateMatrix Covariance);

    /// <summary>
    /// What later observations say about the state: the derivative r of their log density by its mean, and the
    /// precision J with which they alone would know it.
    /// </summary>
    private readonly record struct Evidence(StateMatrix R, StateMatrix J);

    /// <summary>The residuals are y minus the prior mean.</summary>
    public StateSpacePosterior(
        GaussianProcess model,
        StateSpace curve,
        int input,
        Matrix<double> x,
        ReadOnlySpan<double> y,
        double[]? standardErrors,
        Vector<double> residuals) : base(model, x, y, standardErrors)
    {
        _curve = curve;
        _input = input;
        _x = [.. x.Column(input)];
        _order = [.. Enumerable.Range(0, _x.Length)];
        Array.Sort(_x, _order);

        _steps = new (StateMatrix, StateMatrix)[_x.Length];
        _before = new State[_x.Length];
        _after = new State[_x.Length];
        _evidence = new Evidence[_x.Length];
        _inverseDiagonal = new double[_x.Length];
        Alpha = new Vector<double>(_x.Length);

        var noise = NoiseVariances;
        LogMarginalLikelihood = Filter(residuals, noise);
        Smooth(residuals, noise);
    }

    internal override Vector<double> Alpha { get; }
    public override double LogMarginalLikelihood { get; }
    private protected override Vector<double> InverseDiagonal() => [.. _inverseDiagonal];

    private State Prior => new(new StateMatrix(_curve.Size, 1), _curve.Prior);
    private Evidence Nothing => new(new StateMatrix(_curve.Size, 1), new StateMatrix(_curve.Size, _curve.Size));

    /// <summary>
    /// The Kalman filter, from left to right: what the observations so far say. Returns the log density of them all.
    /// </summary>
    private double Filter(Vector<double> residuals, Vector<double> noise)
    {
        // two observations of a Matern12 curve, y = 1 and y = 2. Its variance is 1, the noise is 1, and F = 0.5
        // first:  expect 0, with a variance of 1 for the curve and 1 + 1 = 2 for the observation. It is 1 too high, and
        //         the curve takes 1/2 of that: 0.5, with a variance of 0.5
        // second: expect 0.5 * 0.5 = 0.25, with 0.5^2 * 0.5 + 0.75 = 0.875 for the curve and 1.875 for the observation.
        //         It is 1.75 too high, and the curve takes 0.875 / 1.875 of that: 1.067
        // their matrix Ky = [2, 0.5; 0.5, 2] gives the same density, as its determinant is 3.75 = 2 * 1.875
        var score = 0.0;
        for (var t = 0; t < _x.Length; t++)
        {
            if (t > 0) _steps[t] = _curve.Step(_x[t] - _x[t - 1]);
            _before[t] = t == 0 ? Prior : Move(_after[t - 1], _steps[t]);
            var (mean, covariance) = _before[t];
            var i = _order[t];

            // the curve is the first number of the state, so the first column is its covariance with the whole state
            var variance = covariance[0, 0] + noise[i];
            var error = residuals[i] - mean[0, 0];
            _after[t] = new State(
                mean + error / variance * covariance.Column(0),
                Condition(covariance, PrecisionOf(noise[i])));

            // log p(a, b) = log p(a) + log p(b given a)
            score -= (error * (error / variance) + Math.Log(2 * Math.PI) + Math.Log(variance)) / 2;
        }

        return score;
    }

    /// <summary>The Bryson-Frazier smoother, from right to left: what the later ones add.</summary>
    private void Smooth(Vector<double> residuals, Vector<double> noise)
    {
        // the curve at the first of the two does not know of the second yet
        // second: r = 1.75 / 1.875 = 0.933
        // first:  one step back r is 0.5 * 0.933 = 0.467. The curve moves by its variance times r, from 0.5 to 0.733
        // alpha = Ky^-1 * (1, 2) = (0.267, 0.933) gives the same: 1 * 0.267 + 0.5 * 0.933 = 0.733
        var later = Nothing;
        for (var t = _x.Length - 1; t >= 0; t--)
        {
            if (t < _x.Length - 1) later = MoveBack(_evidence[t + 1], _steps[t + 1]);

            // alpha_i is the derivative of the log density by the prior mean at observation i, and for the first above
            // (1 - 1 * 0.467) / 2 = 0.267
            // 1 / (Ky^-1)_{i,i} is the variance of observation i, given all the others
            var (mean, covariance) = _before[t];
            var i = _order[t];
            var pull = Dot(covariance.Column(0), later.R);
            Alpha[i] = (residuals[i] - mean[0, 0] - pull) / (covariance[0, 0] + noise[i]);
            _inverseDiagonal[i] = 1 / (Condition(covariance, later.J)[0, 0] + noise[i]);

            _evidence[t] = new Evidence(
                later.R + Alpha[i] * Identity(_curve.Size).Column(0),
                later.J + PrecisionOf(noise[i]));
        }
    }

    private protected override (double Shift, double Variance) CurveAt(ReadOnlySpan<double> x)
    {
        var (state, later, _) = At(x[_input]);
        var shift = state.Mean[0, 0] + Dot(state.Covariance.Column(0), later.R);

        return (shift, Condition(state.Covariance, later.J)[0, 0]);
    }

    private protected override (Vector<double> Shift, Matrix<double> Covariance) CurveAt(Matrix<double> points)
    {
        double[] x = [.. points.Column(_input)];
        int[] order = [.. Enumerable.Range(0, x.Length)];
        Array.Sort(x, order);

        var shift = new Vector<double>(x.Length);
        var covariance = new Matrix<double>(x.Length, x.Length);

        // go from point to point and keep shared_i, the covariance of the state here with the curve at point i. A step
        // multiplies it by a matrix. An observation on the way is a stop, as the evidence changes there
        var shared = new StateMatrix[x.Length];
        var next = 0;
        for (var j = 0; j < x.Length; j++)
        {
            var (state, later, end) = At(x[j]);
            if (j > 0)
            {
                var at = x[j - 1];
                var move = Identity(_curve.Size);
                for (; next < end; next++)
                {
                    move = MoveGiven(_evidence[next], _curve.Step(_x[next] - at)) * move;
                    at = _x[next];
                }

                move = MoveGiven(later, _curve.Step(x[j] - at)) * move;
                for (var i = 0; i < j; i++) shared[i] = move * shared[i];
            }

            next = end;
            shared[j] = Condition(state.Covariance, later.J).Column(0);
            shift[order[j]] = state.Mean[0, 0] + Dot(state.Covariance.Column(0), later.R);
            for (var i = 0; i <= j; i++)
            {
                covariance[order[i], order[j]] = covariance[order[j], order[i]] = shared[i][0, 0];
            }
        }

        return (shift, covariance);
    }

    internal override Vector<double> ScoreGradient()
    {
        // the settings change the prior, and F and Q of each step. What follows a step sees only the mean m and the
        // covariance P after it, and there d score = r . dm + sum(W * dP), with W = 1/2 * (r * r^T - (P + J^-1)^-1)
        // the step takes a mean a and a covariance A to m = F * a and P = F * A * F^T + Q, so
        // d score = sum((r * a^T + 2 * W * F * A) * dF) + sum(W * dQ)
        var gradient = new Vector<double>(Model.Kernel.SettingCount + 1); // +1 for noise
        var ofKernel = gradient.AsWritableSpan()[..^1];
        for (var t = 0; t < _x.Length; t++)
        {
            var (r, j) = _evidence[t];
            var w = 0.5 * (r * r.Transpose() - Condition(j, _before[t].Covariance));
            if (t == 0)
            {
                // the prior is what a step without end leaves: F = 0, and Q is the prior covariance
                _curve.AddGradient(double.PositiveInfinity, _curve.Prior, Nothing.J, w, ofKernel);
                continue;
            }

            var (mean, covariance) = _after[t - 1];
            var (f, q) = _steps[t];
            var byF = r * mean.Transpose() + 2 * (w * f * covariance);
            _curve.AddGradient(_x[t] - _x[t - 1], q, byF, w, ofKernel);
        }

        // noise is only on the diagonal of Ky, so there d score = 1/2 * (alpha_i^2 - (Ky^-1)_{i,i}) * d noise_i
        // that of rounding is a share of the variance of the kernel, so it moves with its settings
        var ofVariance = Model.Kernel.Gradient(X.Row(0), X.Row(0));
        for (var i = 0; i < _x.Length; i++)
        {
            var weight = 0.5 * (Alpha[i] * Alpha[i] - _inverseDiagonal[i]);
            if (!Noise.IsRounding(i))
            {
                gradient[^1] += weight * Model.NoiseVariance;
                continue;
            }

            for (var s = 0; s < ofKernel.Length; s++) ofKernel[s] += weight * Noise.RoundingShare * ofVariance[s];
        }

        return gradient;
    }

    /// <summary>
    /// The state at x from the observations up to it, the evidence of those after it, and the first of those.
    /// </summary>
    private (State State, Evidence Later, int Next) At(double x)
    {
        // if several observations are at x itself, any place among them is right
        var found = Array.BinarySearch(_x, x);
        var next = found >= 0 ? found + 1 : ~found;

        return (
            next == 0 ? Prior : Move(_after[next - 1], _curve.Step(x - _x[next - 1])),
            next == _x.Length ? Nothing : MoveBack(_evidence[next], _curve.Step(_x[next] - x)),
            next);
    }

    private static State Move(State state, (StateMatrix F, StateMatrix Q) step)
    {
        var (f, q) = step;

        return new State(f * state.Mean, f * state.Covariance * f.Transpose() + q);
    }

    /// <summary>What later observations say about the state one step before.</summary>
    private static Evidence MoveBack(Evidence later, (StateMatrix F, StateMatrix Q) step)
    {
        // let s be the state before the step. They know the state after it, F * s + noise, with the covariance J^-1,
        // and so F * s with J^-1 + Q
        var (f, q) = step;
        var back = f.Transpose();

        // squared last, so that rounding leaves a precision that is still possible
        return new Evidence(back * later.R, Square(back * RootOfCondition(later.J, q)));
    }

    /// <summary>What the state is multiplied by in a step, if the evidence after it is known.</summary>
    private static StateMatrix MoveGiven(Evidence later, (StateMatrix F, StateMatrix Q) step)
    {
        // on its own the state moves by F and gains Q. The evidence takes the share Q * (Q + J^-1)^-1 of that back
        var (f, q) = step;

        return f - q * Condition(later.J, q) * f;
    }

    /// <summary>The precision of an observation, which sees only the first number of the state.</summary>
    private StateMatrix PrecisionOf(double noise)
    {
        var precision = new StateMatrix(_curve.Size, _curve.Size);
        precision[0, 0] = 1 / noise;

        return precision;
    }
}
