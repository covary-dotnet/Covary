using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.TimeSeries;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using static Covary.Numerics.Tests.TimeSeries.KalmanFilterTests;

namespace Covary.Numerics.Tests.TimeSeries;

public class KalmanSmootherTests
{
    private static readonly Matrix<double> One = Matrix<double>.Identity(1);

    /// <summary>Reads the position of a state that holds a position and a speed.</summary>
    private static readonly Matrix<double> Position = Matrix<double>.From([[1, 0]]);

    [Fact]
    public void Smooth_WhenAStillValueIsReadTwice_AveragesAtBothTimes()
    {
        // expected at 0, and read as 3 and as 6, each with a variance of 1. It does not move in between
        var value = new KalmanSmoother([0], One);
        value.Update([3], One, One);
        value.Predict(One, noise: 0 * One);
        value.Update([6], One, One);

        var states = value.Smooth();

        // all three count the same: (0 + 3 + 6) / 3 = 3, with a variance of 1 / 3. A filter first says 1.5 and 1 / 2
        Assert.Equal(2, states.Length);
        foreach (var (mean, covariance) in states)
        {
            Assert.Equal(3, mean[0], 1e-14);
            Assert.Equal(1 / 3.0, covariance[0, 0], 1e-15);
        }
    }

    [Fact]
    public void Smooth_WhenAValueMoves_TakesAShareOfWhatCameLater()
    {
        var value = new KalmanSmoother([0], One);
        value.Update([3], One, One);
        value.Predict(One, noise: One);
        value.Update([6], One, One);

        var states = value.Smooth();

        // forwards: 1.5 with a variance of 0.5, then 1.5 with 1.5, and a gain of 1.5 / 2.5 = 0.6 gives 4.2 with 0.6
        // backwards: a gain of 0.5 / 1.5 = 1 / 3 gives 1.5 + 2.7 / 3 = 2.4, and 0.5 + (0.6 - 1.5) / 9 = 0.4
        Assert.Equal(2.4, states[0].Mean[0], 1e-14);
        Assert.Equal(0.4, states[0].Covariance[0, 0], 1e-15);
        Assert.Equal(4.2, states[1].Mean[0], 1e-14);
        Assert.Equal(0.6, states[1].Covariance[0, 0], 1e-15);
    }

    [Fact]
    public void Smooth_ForASteadyCar_IsALineThroughAllReadings()
    {
        double[] seconds = [0, 1, 2, 5, 9];
        double[] metres = [0.4, 9.1, 21.3, 48.2, 91.5];

        // almost nothing is known before the readings, as in a regression. A larger variance than 1e8 costs digits, and
        // a smaller one pulls the line towards 0
        var car = new KalmanSmoother([0, 0], 1e8 * Matrix<double>.Identity(2));
        for (var i = 0; i < seconds.Length; i++)
        {
            var dt = i == 0 ? 0 : seconds[i] - seconds[i - 1];
            car.Predict(Matrix<double>.From([[1, dt], [0, 1]]), new Matrix<double>(2, 2));
            car.Update([metres[i]], Position, One);
        }

        var line = LinearRegression.Fit(seconds, metres);
        var states = car.Smooth();
        for (var i = 0; i < seconds.Length; i++)
        {
            Assert.Equal(line.Predict(seconds[i]), states[i + 1].Mean[0], 1e-6);
            Assert.Equal(line.Slopes[0], states[i + 1].Mean[1], 1e-6);
        }
    }

    [Fact]
    public void Smooth_ForRandomModels_MatchesTheNormalDistributionGivenAllReadings()
    {
        // three values that move at each of 8 times, and two readings of them, but none at every third time
        const int times = 8;
        const int read = 2 * times;
        const int size = 3 * (times + 1); // of u, below
        var random = new Random(1);
        for (var trial = 0; trial < 20; trial++)
        {
            // as in KalmanFilterTests, u is the start and then the push of each time, and every state a matrix times u
            var start = RandomCovariance(3, random);
            var smoother = new KalmanSmoother(new double[3], start);
            var states = new List<Matrix<double>> { Block(0, 0, Matrix<double>.Identity(3), 3, size) };
            var covariance = Block(0, 0, start, size, size);
            var observed = new Matrix<double>(read, size);
            var noises = Matrix<double>.Identity(read); // a reading that is left out is only noise, of its own
            double[] readings = [.. Enumerable.Range(0, read).Select(_ => random.NextDouble())];
            for (var t = 0; t < times; t++)
            {
                // every second push moves only one direction, so its covariance is singular
                var direction = Vector<double>.Create(3, _ => random.NextDouble());
                var push = t % 2 == 0 ? RandomCovariance(3, random) : direction.OuterProduct(direction);
                var transition = RandomMatrix(3, 3, random);
                smoother.Predict(transition, push);

                states.Add(transition * states[^1] + Block(0, 3 * t + 3, Matrix<double>.Identity(3), 3, size));
                covariance += Block(3 * t + 3, 3 * t + 3, push, size, size);
                if (t % 3 == 2) continue;

                var (observation, noise) = (RandomMatrix(2, 3, random), RandomCovariance(2, random));
                smoother.Update(readings.AsSpan(2 * t, 2), observation, noise);

                observed += Block(2 * t, 0, observation * states[^1], read, size);
                noises += Block(2 * t, 2 * t, noise - Matrix<double>.Identity(2), read, read);
            }

            // for normal vectors x and y with means of 0, x given y has the mean Cov(x, y) * Var(y)^-1 * y, and the
            // covariance Var(x) - Cov(x, y) * Var(y)^-1 * Cov(y, x)
            var joint = Cholesky<double>.Factorize(observed * covariance * observed.Transpose() + noises);
            var smoothed = smoother.Smooth();
            Assert.Equal(times + 1, smoothed.Length);
            foreach (var (state, (mean, variances)) in states.Zip(smoothed))
            {
                var shared = state * covariance * observed.Transpose();
                var explained = shared * joint.Inverse() * shared.Transpose();
                AssertClose(shared * joint.Solve(Vector<double>.From(readings)), mean, 1e-10);
                AssertClose(state * covariance * state.Transpose() - explained, variances, 1e-10);
            }
        }
    }

    [Fact]
    public void Smooth_WhenAGoodSensorIsLostForAnHour_KeepsItsDigits()
    {
        // good to 10 m, then to 1 mm, then nothing for 1 and for 3600 seconds, and then good to 10 cm and to 10 m
        (double Seconds, double? Metres, double Variance)[] steps =
            [(1, 10.3, 100), (1, 19.9995, 1e-6), (1, null, 0), (3600, null, 0), (1, 36100.25, 0.01), (2, 36125, 100)];
        var car = new KalmanSmoother([0, 0], 1e4 * Matrix<double>.Identity(2));
        foreach (var (dt, metres, variance) in steps)
        {
            car.Predict(
                Matrix<double>.From([[1, dt], [0, 1]]),
                0.5 * Matrix<double>.From([[dt * dt * dt / 3, dt * dt / 2], [dt * dt / 2, dt]]));
            if (metres is { } reading) car.Update([reading], Position, variance * One);
        }

        var states = car.Smooth();

        // Python with 100 digits, by the backward recursion of de Jong (1989), which takes no inverse
        // each row is a position, a speed and their standard deviations
        AssertState([1.0157689522728661, 9.4915112682775957, 17.763687187785708, 8.914577663203922], states[0]);
        AssertState([19.999499997821741, 9.491840069900219, 0.00099999999904835472, 8.8831857492966489], states[2]);
        AssertState([29.491007927149529, 9.4911759214578083, 8.8876933907065481, 8.9015529779851591], states[3]);
        AssertState([36087.9877745404, 12.261146065691421, 4.9196141931407377, 4.9487928591240333], states[4]);

        static void AssertState(double[] expected, SmoothedState state)
        {
            AssertClose(expected.AsSpan(0, 2), state.Mean, 1e-7);
            Assert.Equal(expected[2], Math.Sqrt(state.Covariance[0, 0]), 1e-7 * expected[2]);
            Assert.Equal(expected[3], Math.Sqrt(state.Covariance[1, 1]), 1e-7 * expected[3]);
        }
    }

    [Fact]
    public void Smooth_WhenTheStartIsVague_KeepsItsDigits()
    {
        // a million times less sure than the first reading. Two readings of a steady car leave a line through both
        var car = new KalmanSmoother([0, 0], 0.99e12 * Matrix<double>.Identity(2));
        car.Update([5], Position, One);
        car.Predict(Matrix<double>.From([[1, 1], [0, 1]]), new Matrix<double>(2, 2));
        car.Update([15], Position, One);

        // the start is 5 with a variance of 1, and the speed 15 - 5 with one of 1 + 1. A double has 16 digits, so a
        // variance of 1 beside 1e12 keeps only 4 of them. The second solve for the gain brings the others back
        var (mean, covariance) = car.Smooth()[0];
        AssertClose([5, 10], mean, 1e-5);
        AssertClose(Matrix<double>.From([[1, -1], [-1, 2]]), covariance, 1e-5);
    }

    [Fact]
    public void Smooth_AfterManySteps_SettlesInTheMiddle()
    {
        // KalmanFilterTests has the variances of this filter: 1/2 after a reading, and 1 before the next. Backwards the
        // gain is 1/2, so v = 1/2 + (v - 1) / 4, and v = 1/3
        var level = new KalmanSmoother([0], 100 * One);
        for (var i = 0; i < 10_000; i++)
        {
            level.Predict(One, 0.5 * One);
            level.Update([i % 2], One, One);
        }

        var states = level.Smooth();

        Assert.Equal(1 / 3.0, states[5000].Covariance[0, 0], 1e-14);

        // the readings 0 and 1 take turns, and so do the means, 0.5 - a and 0.5 + a. The most likely ones make
        // (reading - mean)^2 / 1 and the two (step)^2 / 0.5 smallest, so 0.5 - a = 2 * 2 * a / 0.5, and a = 1/18
        Assert.Equal(0.5 + 1 / 18.0, states[5000].Mean[0], 1e-14);
        Assert.Equal(0.5 - 1 / 18.0, states[5001].Mean[0], 1e-14);
    }

    [Fact]
    public void Smooth_WhenManyReadingsFollowAVagueStart_IsTheParabolaThroughThem()
    {
        // 100 metres, 3 metres a second, and 2 metres a second faster each second, and each reading off by about 1
        const int count = 3000;
        var random = new Random(1);
        double[] metres = [.. Enumerable.Range(1, count).Select(t =>
            Normal.FromVariance(100 + 3.0 * t + t * t, 1).Sample(random))];

        var car = new KalmanSmoother([0, 0, 0], 1e6 * Matrix<double>.Identity(3));
        foreach (var reading in metres)
        {
            car.Predict(Matrix<double>.From([[1, 1, 0.5], [0, 1, 1], [0, 0, 1]]), new Matrix<double>(3, 3));
            car.Update([reading], Matrix<double>.From([[1, 0, 0]]), One);
        }

        // metres = position + speed * t + acceleration * t^2 / 2, so a regression finds the start too
        // the acceleration is known to 5e-8. With a single solve for the gain it is off by 5% of that, and after 10,000
        // readings it can be off by more than all of it
        var parabola = LinearRegression.Fit(
            Matrix<double>.Create(count, 2, (i, j) => j == 0 ? i + 1 : (i + 1.0) * (i + 1) / 2), metres);
        var (mean, covariance) = car.Smooth()[0];
        Assert.Equal(5.44e-8, Math.Sqrt(covariance[2, 2]), 0.01e-8);
        Assert.Equal(parabola.Slopes[0], mean[1], 0.01 * Math.Sqrt(covariance[1, 1]));
        Assert.Equal(parabola.Slopes[1], mean[2], 0.01 * Math.Sqrt(covariance[2, 2]));
    }

    [Fact]
    public void Smooth_WhenAValueIsKnown_KeepsIt()
    {
        // the last value is always 1, with a variance of 0, and brings in a push of 2 metres a second each second
        var car = new KalmanSmoother([0, 0, 1], Matrix<double>.From([[1, 0, 0], [0, 1, 0], [0, 0, 0]]));
        foreach (var metres in new[] { 1, 4, 9 })
        {
            car.Predict(Matrix<double>.From([[1, 1, 1], [0, 1, 2], [0, 0, 1]]), new Matrix<double>(3, 3));
            car.Update([metres], Matrix<double>.From([[1, 0, 0]]), 0.01 * One);
        }

        var states = car.Smooth();

        AssertClose([0, 0, 1], states[0].Mean, 1e-13);
        AssertClose([1, 2, 1], states[1].Mean, 1e-13);
        Assert.All(states, state => Assert.Equal(0, state.Covariance[2, 2]));
    }

    [Fact]
    public void Smooth_WhenOnlyASumIsPassedOn_LearnsNothingAboutTheDifference()
    {
        // two values with variances of 1 become their sum, twice, and that is read as 4
        var pair = new KalmanSmoother([0, 0], Matrix<double>.Identity(2));
        pair.Predict(Matrix<double>.From([[1, 1], [1, 1]]), new Matrix<double>(2, 2));
        pair.Update([4], Position, One);

        var (mean, covariance) = pair.Smooth()[0];

        // the sum has a variance of 2, and then 2 / 3, with a mean of 4 * 2 / 3. The difference keeps 0 and 2
        // so each value has the variance (2 / 3 + 2) / 4 = 2 / 3, and both share (2 / 3 - 2) / 4 = -1 / 3
        AssertClose([4 / 3.0, 4 / 3.0], mean, 1e-14);
        AssertClose(Matrix<double>.From([[2 / 3.0, -1 / 3.0], [-1 / 3.0, 2 / 3.0]]), covariance, 1e-14);
    }

    [Fact]
    public void Smooth_WhenAValueFadesToNothing_StillGoesBackToTheStart()
    {
        // after 2,000 halvings a double has nothing left, but the start is still the average of 0 and 1
        var fading = new KalmanSmoother([0], One);
        fading.Update([1], One, One);
        for (var i = 0; i < 2000; i++)
        {
            fading.Predict(0.5 * One, 0 * One);
        }

        var (mean, covariance) = fading.Smooth()[0];

        Assert.Equal(0.5, mean[0], 1e-15);
        Assert.Equal(0.5, covariance[0, 0], 1e-15);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Smooth_WhenOneValueHasOtherUnits_GivesTheSameAnswer(double unit)
    {
        var (metres, other) = (Follow(1), Follow(unit));

        foreach (var (expected, actual) in metres.Zip(other))
        {
            AssertClose([expected.Mean[0], expected.Mean[1]], [actual.Mean[0], actual.Mean[1] / unit], 1e-12);
            Assert.Equal(expected.Covariance[0, 0], actual.Covariance[0, 0], 1e-12);
            Assert.Equal(expected.Covariance[0, 1], actual.Covariance[0, 1] / unit, 1e-12);
            Assert.Equal(expected.Covariance[1, 1], actual.Covariance[1, 1] / unit / unit, 1e-12);
        }

        // the speed is counted in another unit
        static SmoothedState[] Follow(double unit)
        {
            var car = new KalmanSmoother([0, 0], Matrix<double>.From([[100, 0], [0, 400 * unit * unit]]));
            foreach (var metres in new[] { 9.1, 21.3, 29.2 })
            {
                car.Predict(
                    Matrix<double>.From([[1, 1 / unit], [0, 1]]),
                    Matrix<double>.From([[1 / 3.0, unit / 2], [unit / 2, unit * unit]]));
                car.Update([metres], Position, One);
            }

            return car.Smooth();
        }
    }

    [Fact]
    public void Smooth_WhenTheCallerChangesWhatTheyGaveOrWereGiven_IsTheSame()
    {
        var (start, transition) = (Matrix<double>.Identity(2), Matrix<double>.From([[1, 1], [0, 1]]));
        var car = new KalmanSmoother([0, 0], start);
        car.Predict(transition, Matrix<double>.Identity(2));
        car.Update([1], Position, One);
        var first = car.Smooth();
        var (before, after) = (first[0].Mean[..], first[1].Mean[..]);

        (start[0, 0], transition[0, 1], first[0].Mean[0], first[1].Mean[0]) = (5, 6, 7, 8);
        var second = car.Smooth();

        Assert.Equal(before.ToArray(), second[0].Mean.ToArray());
        Assert.Equal(after.ToArray(), second[1].Mean.ToArray());
    }

    [Fact]
    public void Smooth_BeforeAnyStep_IsTheStart()
    {
        var (mean, covariance) = Assert.Single(new KalmanSmoother([1, 2], Matrix<double>.Identity(2)).Smooth());

        Assert.Equal([1, 2], mean.ToArray());
        AssertRows(covariance, [1, 0], [0, 1]);
    }

    [Fact]
    public void Smoother_WhenAnArgumentIsNotUsable_ThrowsAndChangesNothing()
    {
        var identity = Matrix<double>.Identity(2);
        var impossible = Matrix<double>.From([[1, 2], [2, 1]]);
        var car = new KalmanSmoother([0, 0], identity);

        Assert.Throws<ArgumentException>("mean", () => new KalmanSmoother([double.NaN], One));
        Assert.Throws<ArgumentException>("covariance", () => new KalmanSmoother([0, 0], One));
        Assert.Throws<CalculationException>(() => new KalmanSmoother([0, 0], impossible));
        Assert.Throws<ArgumentException>("transition", () => car.Predict(One, identity));
        Assert.Throws<CalculationException>(() => car.Predict(identity, impossible));
        Assert.Throws<ArgumentException>("reading", () => car.Update([double.NaN], Position, One));
        Assert.Throws<ArgumentException>("observation", () => car.Update([1], One, One));
        Assert.Throws<CalculationException>(() => car.Update([1, 2], identity, Matrix<double>.From([[1, 0], [0, 0]])));

        // the second value is beside a start that is 1e13 times less sure
        var tooSure = Matrix<double>.From([[1, 0], [0, 1e-13]]);
        Assert.Throws<CalculationException>(() => car.Update([1, 2], identity, tooSure));
        Assert.Equal([0, 0], Assert.Single(car.Smooth()).Mean.ToArray());
    }
}
