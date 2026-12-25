using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>
/// A state of one to three values that moves, and up to three readings of it at each time. Every random part is a mix
/// of independent normal numbers with a variance of 1: a row of Start * e, Noise * e or Error * e.
/// </summary>
/// <remarks>
/// Every number is a whole one times a power of 2, also in the covariances, so a double holds it exactly.
/// </remarks>
internal sealed record KalmanModel(double[] Mean, double[][] Start, KalmanModel.Step[] Steps)
{
    /// <summary>
    /// The state becomes Transition * state + Push + Noise * e, and is then read as Observation * state + Error * e.
    /// Without a row of Observation, nothing is read.
    /// </summary>
    public sealed record Step(
        double[][] Transition, double[] Push, double[][] Noise,
        double[][] Observation, double[][] Error, double[] Reading);

    private sealed record Sensor(int[] Row, int[] Error, int Reading);

    public static Generator<KalmanModel> Draw { get; } =
        from size in Generate.Between(1, 3)
        from units in Generate.Elements(0, 0, -20, 20).Array(size, size)
        from mean in Generate.Between(-9, 9).Array(size, size)
        from start in Table(size, 3)
        from vague in Generate.Elements(0, 0, 8)
        from steps in DrawStep(size).Array(1, 5)
        let unit = units.Select(power => Math.ScaleB(1, power)).ToArray()
        select new KalmanModel(
            [.. mean.Select((m, i) => unit[i] * m)],
            Scale(start, i => unit[i] * (1 << vague), _ => 1),
            [.. steps.Select(step => step with
            {
                Transition = Scale(step.Transition, i => unit[i], j => 1 / unit[j]),
                Push = [.. step.Push.Select((push, i) => unit[i] * push)],
                Noise = Scale(step.Noise, i => unit[i], _ => 1),
                Observation = Scale(step.Observation, _ => 1, j => 1 / unit[j])
            })]);

    private static Generator<Step> DrawStep(int size) =>
        from transition in Table(size, 2)
        from stays in Generate.Boolean() // most of the state stays as it is, as with a position and a speed
        from push in Generate.Frequency(
            (2, Generate.Constant(new int[size])), (1, Generate.Between(-9, 9).Array(size, size)))
        from noise in Table(size, 3)
        from noisePower in Generate.Elements(0, 0, -10, 10) // hardly any noise, or a long time without a reading
        from isNoisy in Generate.Boolean()
        from halvings in Generate.Elements(0, 0, 3, 10)
        from sensors in Generate.Build(
            Generate.Between(-3, 3).Array(size, size), Generate.Between(-2, 2).Array(3, 3), Generate.Between(-30, 30),
            (row, error, reading) => new Sensor(row, error, reading)).Array(0, 3)
        select new Step(
            [.. transition.Select((row, i) => row.Select((f, j) => stays && i >= j ? i == j ? 1 : 0 : f).ToArray())],
            [.. push.Select(p => (double)p)],
            Scale(noise, _ => isNoisy ? Math.ScaleB(1, noisePower) : 0, _ => 1),
            [.. sensors.Select(sensor => sensor.Row.Select(h => (double)h).ToArray())],
            // the errors of two sensors can share a part, but each has a part of its own
            [.. sensors.Select((sensor, i) => Enumerable.Range(0, sensors.Length).Select(j =>
                Math.ScaleB(j < i ? sensor.Error[j] : j == i ? 1 : 0, -halvings)).ToArray())],
            [.. sensors.Select(sensor => (double)sensor.Reading)]);

    private static Generator<double[][]> Table(int size, int most) =>
        Generate.Between(-most, most).Select(x => (double)x).Array(size, size).Array(size, size);

    private static double[][] Scale(double[][] table, Func<int, double> row, Func<int, double> column) =>
        [.. table.Select((values, i) => values.Select((value, j) => row(i) * value * column(j)).ToArray())];

    /// <summary>The covariance of table * e.</summary>
    public static Matrix<double> Covariance(double[][] table) =>
        Matrix<double>.Create(table.Length, table.Length, (i, j) => table[i].Zip(table[j], (a, b) => a * b).Sum());

    /// <summary>
    /// The state at the start and after each step, given all readings, in exact fractions. LastSquare is the square of
    /// the distance of the last reading from what the ones before say, in standard deviations, and Squares is the sum
    /// of all.
    /// </summary>
    /// <remarks>
    /// StartRatio is the largest variance that one of the first readings is expected with, as many as the state has
    /// values. It is a multiple of the variance of its own error. TermRatio is the same of all readings, but with the
    /// size of the terms of that variance, which can cancel.
    /// </remarks>
    public Answer GivenAllReadings()
    {
        // write every state and every reading as a mean plus a row of factors of all the normal numbers there are
        var numbers = Start[0].Length + Steps.Sum(step => step.Noise[0].Length + step.Error.Length);
        var used = 0;
        Mix[] Random(double[][] table)
        {
            var first = used;
            used += table.Length == 0 ? 0 : table[0].Length;
            return [.. table.Select(row =>
            {
                var factors = new Fraction[numbers];
                for (var j = 0; j < row.Length; j++) factors[first + j] = (Fraction)row[j];
                return new Mix(0, factors);
            })];
        }

        Mix[] Times(double[][] table, Mix[] mixes, Mix[] random, double[] constants) =>
            [.. table.Select((row, i) => row.Select((factor, j) => mixes[j].Times((Fraction)factor))
                .Aggregate(random[i].Plus((Fraction)constants[i]), (sum, mix) => sum.Plus(mix)))];

        Mix[] state = [.. Random(Start).Select((mix, i) => mix.Plus((Fraction)Mean[i]))];
        List<Mix> states = [.. state], readings = [];

        // how large the terms are that make up a mean and a standard deviation, as those can cancel
        double[] means = [.. Mean.Select(Math.Abs)], deviations = SumOfSizes(Start), sizes = Sum(means, deviations);
        var termRatio = 0.0;
        foreach (var step in Steps)
        {
            means = Sum(Terms(step.Transition, means), [.. step.Push.Select(Math.Abs)]);
            deviations = Sum(Terms(step.Transition, deviations), SumOfSizes(step.Noise));
            sizes = [.. sizes, .. Sum(means, deviations)];
            var ratios = Terms(step.Observation, deviations).Zip(step.Error, (d, row) => d / row.Max(Math.Abs));
            termRatio = Math.Max(termRatio, ratios.Select(ratio => ratio * ratio).DefaultIfEmpty().Max());

            state = Times(step.Transition, state, Random(step.Noise), step.Push);
            states.AddRange(state);
            readings.AddRange(Times(step.Observation, state, Random(step.Error), new double[step.Reading.Length]));
        }

        // then all of them together are normal. A reading z is taken out of the others: each moves by its covariance
        // with z, divided by the variance of z, for each unit that z is off
        Mix[] all = [.. readings, .. states];
        double[] read = [.. Steps.SelectMany(step => step.Reading)];
        var last = Steps.LastOrDefault(step => step.Reading.Length > 0)?.Reading.Length ?? 0;
        Fraction[] mean = [.. all.Select(mix => mix.Mean)];
        var covariance = all.Select(a => all.Select(b => a.CovarianceWith(b)).ToArray()).ToArray();
        double[] own = [.. Steps.SelectMany(step => step.Error.Select((row, i) => row[i] * row[i]))];
        var (logLikelihood, lastSquare, squares, startRatio) = (0.0, (Fraction)0, 0.0, 0.0);
        for (var z = 0; z < read.Length; z++)
        {
            var (variance, error) = (covariance[z][z], (Fraction)read[z] - mean[z]);
            var square = error * error / variance;
            logLikelihood -= (Math.Log(2 * Math.PI * variance.ToDouble()) + square.ToDouble()) / 2;
            squares += square.ToDouble();
            if (z >= read.Length - last) lastSquare += square;
            if (z < Mean.Length) startRatio = Math.Max(startRatio, variance.ToDouble() / own[z] - 1);

            for (var i = z + 1; i < all.Length; i++)
            {
                if (covariance[i][z] == 0) continue;
                var share = covariance[i][z] / variance;
                mean[i] += share * error;
                for (var j = z + 1; j < all.Length; j++) covariance[i][j] -= share * covariance[z][j];
            }
        }

        var size = Mean.Length;
        return new Answer([.. Enumerable.Range(0, Steps.Length + 1).Select(t =>
        {
            var at = read.Length + t * size;
            return new State(
                [.. mean[at..(at + size)].Select(m => m.ToDouble())],
                [.. covariance[at..(at + size)].Select(row =>
                    row[at..(at + size)].Select(value => value.ToDouble()).ToArray())],
                sizes[(t * size)..((t + 1) * size)]);
        })], logLikelihood, lastSquare.ToDouble(), squares, startRatio, termRatio);
    }

    private static double[] Sum(double[] a, double[] b) => [.. a.Zip(b, (x, y) => x + y)];

    private static double[] SumOfSizes(double[][] table) => [.. table.Select(row => row.Sum(Math.Abs))];

    private static double[] Terms(double[][] table, double[] sizes) =>
        [.. table.Select(row => row.Zip(sizes, (factor, size) => Math.Abs(factor) * size).Sum())];

    public sealed record Answer(
        State[] States, double LogLikelihood, double LastSquare, double Squares, double StartRatio, double TermRatio)
    {
        /// <summary>The share of an answer that rounding can take.</summary>
        /// <remarks>
        /// Beside a variance of 1e12, one of 1 keeps about 4 of its 16 digits, as KalmanFilter says. So rounding takes
        /// 1e-16 times the largest ratio of two variances of one value, and the steps add up to 100 times that at most.
        /// </remarks>
        public double Rounding { get; } = 1e-9 + 1e-14 * Math.Max(TermRatio, LargestRatio(States));

        private static double LargestRatio(State[] states) => Enumerable.Range(0, states[0].Mean.Length).Max(i =>
        {
            var variances = states.Select(state => state.Covariance[i][i]).Where(variance => variance > 0);
            return Math.Pow(states.Max(state => state.Sizes[i]), 2) / variances.DefaultIfEmpty(double.MaxValue).Min();
        });
    }

    /// <summary>Sizes says how large the terms are that each value was made from.</summary>
    public sealed record State(double[] Mean, double[][] Covariance, double[] Sizes);

    /// <summary>Mean + the sum of factor * normal number.</summary>
    private sealed record Mix(Fraction Mean, Fraction[] Factors)
    {
        public Mix Plus(Fraction constant) => this with { Mean = Mean + constant };

        public Mix Plus(Mix other) =>
            new(Mean + other.Mean, [.. Factors.Zip(other.Factors, (a, b) => a == 0 ? b : b == 0 ? a : a + b)]);

        public Mix Times(Fraction factor) =>
            new(Mean * factor, [.. Factors.Select(value => value == 0 ? value : value * factor)]);

        public Fraction CovarianceWith(Mix other)
        {
            Fraction sum = 0;
            for (var i = 0; i < Factors.Length; i++)
            {
                if (Factors[i] != 0 && other.Factors[i] != 0) sum += Factors[i] * other.Factors[i];
            }

            return sum;
        }
    }
}
