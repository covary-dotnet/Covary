using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.TimeSeries;

public class KalmanFilterTests
{
    private static readonly Matrix<double> One = Matrix<double>.Identity(1);

    /// <summary>Reads the position of a state that holds a position and a speed.</summary>
    private static readonly Matrix<double> Position = Matrix<double>.From([[1, 0]]);

    // the flow of the Nile at Aswan each year, 1871 to 1970, in 10^8 cubic metres
    private static readonly double[] Nile =
    [
        1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960, 1180, 799, 958, 1140,
        1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694, 940, 833, 701, 916, 692, 1020, 1050, 969,
        831, 726, 456, 824, 702, 1120, 1100, 832, 764, 821, 768, 845, 864, 862, 698, 845, 744, 796, 1040, 759,
        781, 865, 845, 944, 984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801, 1040, 860, 874, 848, 890,
        744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170, 912, 746, 919, 718, 714, 740
    ];

    [Fact]
    public void Update_WhenAThermometerIsRead_MovesTowardsTheReading()
    {
        // 18 degrees, give or take 2, and a reading of 20.3 that is off by about 0.5
        var room = new KalmanFilter([18], 4 * One);

        room.Update([20.3], observation: One, noise: 0.25 * One);

        // the gain is 4 / (4 + 0.25) = 16 / 17, so the mean is 18 + 2.3 * 16 / 17 and the variance (1 - 16 / 17) * 4
        Assert.Equal(18 + 2.3 * 16 / 17, room.Mean[0], 1e-14);
        Assert.Equal(4 / 17.0, room.Covariance[0, 0], 1e-15);
        Assert.Equal(Normal.FromVariance(18, 4.25).LogDensity(20.3), room.LogLikelihood, 1e-14);
    }

    [Fact]
    public void Predict_WhenTimePasses_MovesThePositionAndIsLessSure()
    {
        var car = new KalmanFilter([5, 10], Matrix<double>.From([[1, 0], [0, 4]]));

        car.Predict(
            transition: Matrix<double>.From([[1, 2], [0, 1]]), noise: Matrix<double>.From([[0.5, 0], [0, 0.25]]));

        // 2 seconds at 10 metres a second. The variance of position + 2 * speed is 1 + 4 * 4, plus 0.5
        Assert.Equal([25, 10], car.Mean.ToArray());
        AssertRows(car.Covariance, [17.5, 8], [8, 4.25]);
    }

    [Fact]
    public void Filter_WhenReadingsHaveGaps_FollowsTheCar()
    {
        (double Seconds, double Metres)[] fixes = [(0, 0.4), (1, 9.1), (2, 21.3), (3, 29.2), (8, 80.9), (9, 89.6)];

        var car = Follow(fixes, new KalmanFilter([0, 0], Matrix<double>.From([[100, 0], [0, 400]])), noise: 1);

        // the same steps in Python with 60 digits
        AssertClose([90.047413606195269, 9.7111131314109664], car.Mean, 1e-12);
        Assert.Equal(0.84356101686109136, Math.Sqrt(car.Covariance[0, 0]), 1e-13);
        Assert.Equal(0.91772209850230253, Math.Sqrt(car.Covariance[1, 1]), 1e-13);
        Assert.Equal(-17.023875002085203, car.LogLikelihood, 1e-12);
    }

    [Fact]
    public void Filter_WhenAGoodSensorIsLostForTenMinutes_KeepsItsDigits()
    {
        // right to 1 cm. After the gap the variance is 4e11 times that of a reading. At the start that is too much
        (double Seconds, double Metres)[] fixes = [(0, 0.02), (1, 10.01), (2, 20), (602, 6000.03), (603, 6009.5)];

        var start = Matrix<double>.From([[100, 0], [0, 400]]);
        var car = Follow(fixes, new KalmanFilter([0, 0], start), noise: 0.01 * 0.01);

        // the same steps in Python with 60 digits. With (I - K * H) * P the fourth number has only 7 right digits
        AssertClose([6009.5000006453808, 9.4694634750031159], car.Mean, 1e-10);
        Assert.Equal(0.0099999933513594735, Math.Sqrt(car.Covariance[0, 0]), 1e-12);
        Assert.Equal(0.40838066522662772, Math.Sqrt(car.Covariance[1, 1]), 1e-10);
        Assert.Equal(-20.331404947899568, car.LogLikelihood, 1e-9);
    }

    [Fact]
    public void Filter_ForRandomModels_MatchesTheNormalDistributionOfAllReadings()
    {
        // three values that move, and two readings of them at each of 8 times
        const int times = 8;
        const int read = 2 * times;
        const int size = 3 * (times + 1); // of u, below
        var random = new Random(1);
        for (var trial = 0; trial < 20; trial++)
        {
            // everything random is one long vector u: the start, and then the push of each time
            // the state is a matrix times u, and so are the readings, apart from their noise
            var start = RandomCovariance(3, random);
            var filter = new KalmanFilter(new double[3], start);
            var state = Block(0, 0, Matrix<double>.Identity(3), 3, size);
            var covariance = Block(0, 0, start, size, size);
            var observed = new Matrix<double>(read, size);
            var noises = new Matrix<double>(read, read);
            double[] readings = [.. Enumerable.Range(0, read).Select(_ => random.NextDouble())];
            for (var t = 0; t < times; t++)
            {
                var (transition, push) = (RandomMatrix(3, 3, random), RandomCovariance(3, random));
                var (observation, noise) = (RandomMatrix(2, 3, random), RandomCovariance(2, random));

                filter.Predict(transition, push);
                filter.Update(readings.AsSpan(2 * t, 2), observation, noise);

                state = transition * state + Block(0, 3 * t + 3, Matrix<double>.Identity(3), 3, size);
                covariance += Block(3 * t + 3, 3 * t + 3, push, size, size);
                observed += Block(2 * t, 0, observation * state, read, size);
                noises += Block(2 * t, 2 * t, noise, read, read);
            }

            // for two normal vectors x and y with means of 0, the mean of x given y is Cov(x, y) * Var(y)^-1 * y
            var joint = observed * covariance * observed.Transpose() + noises;
            var solved = Cholesky<double>.Factorize(joint).Solve(Vector<double>.From(readings));

            AssertClose(state * covariance * observed.Transpose() * solved, filter.Mean, 1e-10);
            Assert.Equal(
                new MultivariateNormal(new double[read], joint).LogDensity(readings), filter.LogLikelihood, 1e-10);
        }
    }

    [Fact]
    public void LogLikelihood_WhenReadingsHaveNoError_IsThatOfAnArmaSeries()
    {
        // y_t = 0.7 * y_{t-1} + e_t + 0.4 * e_{t-1}, with a variance of 1 for e. The state is y_t and 0.4 * e_t
        const double phi = 0.7;
        const double theta = 0.4;
        var random = new Random(1);
        double[] y = [.. Enumerable.Range(0, 60).Select(_ => 3 * random.NextDouble() - 1.5)];

        // the covariance of y with itself k steps later, from any textbook on time series
        var variance = (1 + 2 * phi * theta + theta * theta) / (1 - phi * phi);
        double Covariance(int k) => k == 0 ? variance : Math.Pow(phi, k - 1) * (phi * variance + theta);

        var push = Matrix<double>.From([[1, theta], [theta, theta * theta]]);
        var arma = new KalmanFilter([0, 0], Matrix<double>.From([[variance, theta], [theta, theta * theta]]));
        foreach (var value in y)
        {
            arma.Update([value], Position, noise: 1e-11 * One); // instead of 0
            arma.Predict(Matrix<double>.From([[phi, 1], [0, 0]]), push);
        }

        var joint = new MultivariateNormal(
            new double[60], Matrix<double>.Create(60, 60, (i, j) => Covariance(Math.Abs(i - j))));
        Assert.Equal(joint.LogDensity(y), arma.LogLikelihood, 1e-8);
    }

    [Fact]
    public void LogLikelihood_OfTheNile_IsHighestAtThePublishedVariances()
    {
        // the level of the river wanders, and each year is off from it. Durbin and Koopman, Time Series Analysis by
        // State Space Methods, give variances of 15099 for a year and 1469.1 for the level
        var highest = LogLikelihood(year: 15099, level: 1469.1);

        Assert.True(highest > LogLikelihood(1.005 * 15099, 1469.1));
        Assert.True(highest > LogLikelihood(0.995 * 15099, 1469.1));
        Assert.True(highest > LogLikelihood(15099, 1.005 * 1469.1));
        Assert.True(highest > LogLikelihood(15099, 0.995 * 1469.1));

        double LogLikelihood(double year, double level)
        {
            var river = new KalmanFilter([Nile[0]], year * One);
            foreach (var flow in Nile[1..])
            {
                river.Predict(One, level * One);
                river.Update([flow], One, year * One);
            }

            return river.LogLikelihood;
        }
    }

    [Fact]
    public void Update_AfterManyReadings_SettlesAtTheGainOfExponentialSmoothing()
    {
        // with p the variance before a reading, gain = p / (p + 1), and the next p is gain + 0.5
        // so p^2 = 0.5 * p + 0.5 and p = 1. The gain is 1/2, which is also the variance after a reading
        var level = new KalmanFilter([0], 100 * One);
        for (var i = 0; i < 50; i++)
        {
            level.Predict(One, 0.5 * One);
            level.Update([0], One, One);
        }

        level.Predict(One, 0.5 * One);
        level.Update([8], One, One);

        Assert.Equal(4, level.Mean[0], 1e-14);
        Assert.Equal(0.5, level.Covariance[0, 0], 1e-14);
    }

    [Fact]
    public void Update_WithTwoReadingsAtOnce_IsTheSameAsOneAfterTheOther()
    {
        var start = Matrix<double>.From([[2, 0.5], [0.5, 1]]);
        var (together, apart) = (new KalmanFilter([1, 2], start), new KalmanFilter([1, 2], start));

        together.Update([1.5, 4], Matrix<double>.From([[1, 0], [1, 1]]), Matrix<double>.From([[0.3, 0], [0, 0.2]]));
        apart.Update([4], Matrix<double>.From([[1, 1]]), 0.2 * One);
        apart.Update([1.5], Position, 0.3 * One);

        AssertClose(apart.Mean, together.Mean, 1e-14);
        AssertClose(apart.Covariance, together.Covariance, 1e-14);
        Assert.Equal(apart.LogLikelihood, together.LogLikelihood, 1e-14);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1e6)]
    public void Filter_InOtherUnits_GivesTheSameAnswer(double unit)
    {
        (double Seconds, double Metres)[] fixes = [(0, 0.4), (1, 9.1), (2, 21.3), (5, 48.2)];
        var start = Matrix<double>.From([[100, 0], [0, 400]]);

        var metres = Follow(fixes, new KalmanFilter([0, 0], start), noise: 1);
        var other = Follow(
            [.. fixes.Select(fix => (fix.Seconds, fix.Metres * unit))],
            new KalmanFilter([0, 0], unit * unit * start), noise: unit * unit, unit);

        AssertClose(metres.Mean, other.Mean / unit, 1e-12);
        AssertClose(metres.Covariance, other.Covariance / (unit * unit), 1e-12);
    }

    [Fact]
    public void Filter_WhenTheHalvesOfACovarianceDifferALittle_AcceptsIt()
    {
        // more than an inverse loses to rounding, but it moves these answers by no more than 1e-6
        var covariance = Matrix<double>.From([[1, 0.5 + 1e-6], [0.5, 1]]);
        var filter = new KalmanFilter([0, 0], covariance);

        filter.Predict(Matrix<double>.Identity(2), covariance);
        filter.Update([1, 1], Matrix<double>.Identity(2), covariance);

        // the state has twice the covariance of the error, so it takes over two thirds
        AssertClose([2 / 3.0, 2 / 3.0], filter.Mean, 1e-6);
    }

    [Fact]
    public void NormalizedInnovationSquared_WhenNothingWasRead_IsNaNAndNotAPerfectZero()
    {
        var level = new KalmanFilter([5], One);
        Assert.Equal(double.NaN, level.NormalizedInnovationSquared);

        level.Predict(One, One);
        Assert.Equal(double.NaN, level.NormalizedInnovationSquared);

        level.Update([5], One, One); // exactly what was expected
        Assert.Equal(0, level.NormalizedInnovationSquared);
    }

    [Fact]
    public void NormalizedInnovationSquared_WhenTimePasses_IsStillThatOfTheLastReading()
    {
        var level = new KalmanFilter([5], One);

        level.Update([7], One, One);
        level.Predict(One, One);

        // 2 more than expected, with a variance of 1 + 1
        Assert.Equal(2, level.NormalizedInnovationSquared, 1e-15);
    }

    [Fact]
    public void NormalizedInnovationSquared_WhenTheSquareOfTheErrorOverflows_IsStillRight()
    {
        var level = new KalmanFilter([0], 1e300 * One);

        level.Update([1e155], One, 1e300 * One);

        // 1e155^2 / (1e300 + 1e300)
        Assert.Equal(5e9, level.NormalizedInnovationSquared, 1e-5);
    }

    [Fact]
    public void Update_WhenTheStartIsTooUnsure_ThrowsAndChangesNothing()
    {
        // a million kilometres beside a metre
        var car = new KalmanFilter([0, 0], 1e18 * Matrix<double>.Identity(2));

        var error = Assert.Throws<CalculationException>(() => car.Update([5], Position, One));

        Assert.Contains("The start expects reading[0] with a variance of", error.Message);
        Assert.Equal([0, 0], car.Mean.ToArray());
        Assert.Equal(0, car.LogLikelihood);

        // the position is known, but the speed is not, so it is the second reading that is lost
        var fast = new KalmanFilter([0, 0], Matrix<double>.From([[1, 0], [0, 1e18]]));
        fast.Update([5], Position, One);
        fast.Predict(Matrix<double>.From([[1, 1], [0, 1]]), new Matrix<double>(2, 2));
        Assert.Throws<CalculationException>(() => fast.Update([5], Position, One));
    }

    [Fact]
    public void Update_WhenAValueHasNoError_Throws()
    {
        // a steady car is known after two readings without an error, and a third could then contradict them
        var car = new KalmanFilter([0, 0], Matrix<double>.Identity(2));
        var both = Matrix<double>.Identity(2);

        var error = Assert.Throws<CalculationException>(() => car.Update([1], Position, new Matrix<double>(1, 1)));
        Assert.Contains("such as 1e-9 of those in the start", error.Message);

        // the second has no error, or their difference has none, or it is 5 times the first and rounding hides that
        Assert.Throws<CalculationException>(() => car.Update([1, 2], both, Matrix<double>.From([[1, 0], [0, 0]])));
        Assert.Throws<CalculationException>(() => car.Update([1, 2], both, Matrix<double>.From([[1, 1], [1, 1]])));
        var hidden = Assert.Throws<CalculationException>(
            () => car.Update([1, 2], both, Matrix<double>.From([[0.07, 0.35], [0.35, 1.75]])));
        Assert.Contains("one that the others decide", hidden.Message);
        Assert.Equal([0, 0], car.Mean.ToArray());
    }

    [Theory]
    [InlineData(100, 0)]
    [InlineData(100_000, 0)]
    [InlineData(100_000, 0.9)] // both are off in the same way, such as by the weather
    public void Update_WhenTwoSensorsReadTheSameAfterALongGap_TakesTheirAverage(double seconds, double correlation)
    {
        // both are good to 1 cm, and after the gap nothing else says where the car is
        var car = new KalmanFilter([0, 0], Matrix<double>.From([[100, 0], [0, 400]]));
        var twice = Matrix<double>.From([[1, 0], [1, 0]]);
        var noise = 0.0001 * Matrix<double>.From([[1, correlation], [correlation, 1]]);
        foreach (var t in new[] { 1, 1, seconds })
        {
            car.Predict(
                Matrix<double>.From([[1, t], [0, 1]]),
                0.5 * Matrix<double>.From([[t * t * t / 3, t * t / 2], [t * t / 2, t]]));
            car.Update([10, 10.01], twice, noise);
        }

        // solved together, the variances of 1e14 that they share leave neither the average nor its error
        Assert.Equal(10.005, car.Mean[0], 1e-6);
        Assert.Equal(0.0001 * (1 + correlation) / 2, car.Covariance[0, 0], 1e-9);
    }

    [Fact]
    public void Update_WhenAlmostNothingIsKnownAnyMore_IsAsSureAsTheReading()
    {
        var level = new KalmanFilter([0], One);
        level.Update([0], One, One);

        level.Predict(One, 1e30 * One);
        level.Update([5], One, One);

        Assert.Equal(5, level.Mean[0], 1e-14);
        Assert.Equal(1, level.Covariance[0, 0], 1e-14);
    }

    [Fact]
    public void Update_WhenTheStartIsMuchLessSureThanASensor_KeepsItsDigits()
    {
        // 1 km beside 1 mm. Two readings leave a line through both: a speed of 10.002, with a variance of 2 * 0.001^2
        var car = new KalmanFilter([0, 0], Matrix<double>.From([[1e6, 0], [0, 400]]));
        var (still, noise) = (new Matrix<double>(2, 2), 0.001 * 0.001 * One);

        car.Update([5], Position, noise);
        car.Predict(Matrix<double>.From([[1, 1], [0, 1]]), still);
        car.Update([15.002], Position, noise);

        AssertClose([15.002, 10.002], car.Mean, 1e-6);
        Assert.Equal(2e-6, car.Covariance[1, 1], 1e-9);
    }

    [Fact]
    public void Filter_WhenAPushIsKnown_TakesItAsAStateThatIsAlwaysOne()
    {
        // from rest, 2 metres a second faster each second: after 1, 2 and 3 seconds it is at 1, 4 and 9
        var car = new KalmanFilter([0, 0, 1], Matrix<double>.From([[1, 0, 0], [0, 1, 0], [0, 0, 0]]));
        foreach (var metres in new[] { 1, 4, 9 })
        {
            car.Predict(Matrix<double>.From([[1, 1, 1], [0, 1, 2], [0, 0, 1]]), new Matrix<double>(3, 3));
            car.Update([metres], Matrix<double>.From([[1, 0, 0]]), 0.01 * One);
        }

        AssertClose([9, 6, 1], car.Mean, 1e-13);
        Assert.Equal(0, car.Covariance[2, 2]);
    }

    [Fact]
    public void Filter_WhenGivenNoCovariance_Throws()
    {
        var impossible = Matrix<double>.From([[1, 2], [2, 1]]);
        var identity = Matrix<double>.Identity(2);
        var car = new KalmanFilter([0, 0], identity);

        Assert.Throws<CalculationException>(() => new KalmanFilter([0, 0], impossible));
        Assert.Throws<CalculationException>(() => car.Predict(identity, impossible));
        Assert.Throws<CalculationException>(() => car.Update([1, 2], identity, impossible));
        Assert.Throws<CalculationException>(() => car.Update([1], Position, -0.5 * One));
        Assert.Throws<ArgumentException>("noise", () => car.Predict(identity, Matrix<double>.From([[1, 0.5], [0, 1]])));
    }

    [Fact]
    public void Filter_WhenAnArgumentIsNotUsable_NamesIt()
    {
        var identity = Matrix<double>.Identity(2);
        var car = new KalmanFilter([0, 0], identity);

        Assert.Throws<ArgumentException>("mean", () => new KalmanFilter([], new Matrix<double>(0, 0)));
        Assert.Throws<ArgumentException>("mean", () => new KalmanFilter([double.NaN], One));
        Assert.Throws<ArgumentException>("covariance", () => new KalmanFilter([0, 0], One));
        Assert.Throws<ArgumentException>("transition", () => car.Predict(One, identity));
        Assert.Throws<ArgumentException>("noise", () => car.Predict(identity, One));
        Assert.Throws<ArgumentException>("reading", () => car.Update([double.NaN], Position, One));
        Assert.Throws<ArgumentException>("observation", () => car.Update([1], One, One));
        Assert.Throws<ArgumentException>("observation", () => car.Update([1, 2], Position, identity));
        Assert.Throws<ArgumentException>("noise", () => car.Update([1], Position, identity));
    }

    [Fact]
    public void Predict_WhenTheCallerChangedWhatTheyGaveOrWereGiven_IsTheSame()
    {
        double[] start = [1, 2];
        var covariance = Matrix<double>.From([[2, 0.5], [0.5, 1]]);
        var untouched = new KalmanFilter(start, covariance);
        var filter = new KalmanFilter(start, covariance);

        // such as sorting the mean, or scaling it for a plot
        var (mean, given) = (filter.Mean, filter.Covariance);
        (start[0], covariance[0, 0], mean[0], given[0, 0]) = (5, 6, 7, 8);

        var transition = Matrix<double>.From([[1, 1], [0, 1]]);
        foreach (var each in new[] { untouched, filter })
        {
            each.Predict(transition, Matrix<double>.Identity(2));
            each.Update([4], Position, One);
        }

        Assert.Equal(untouched.Mean.ToArray(), filter.Mean.ToArray());
        AssertRows(filter.Covariance, untouched.Covariance.Row(0).ToArray(), untouched.Covariance.Row(1).ToArray());

        // and by hand: a mean of 3 and a variance of 2 + 2 * 0.5 + 1 + 1 = 5 before the reading of 4
        Assert.Equal(3 + 5 / 6.0, filter.Mean[0], 1e-14);
        Assert.Equal(5 / 6.0, filter.Covariance[0, 0], 1e-14);
    }

    /// <summary>Follows a position and a speed, where the speed changes by a variance of 0.5 each second.</summary>
    private static KalmanFilter Follow(
        (double Seconds, double Metres)[] fixes, KalmanFilter car, double noise, double unit = 1)
    {
        var time = 0.0;
        foreach (var (seconds, metres) in fixes)
        {
            var dt = seconds - time;
            time = seconds;
            car.Predict(
                Matrix<double>.From([[1, dt], [0, 1]]),
                0.5 * unit * unit * Matrix<double>.From([[dt * dt * dt / 3, dt * dt / 2], [dt * dt / 2, dt]]));
            car.Update([metres], Position, noise * One);
        }

        return car;
    }

    /// <summary>A matrix of zeros, apart from a block that starts at a row and a column.</summary>
    internal static Matrix<double> Block(int row, int column, Matrix<double> block, int rows, int columns) =>
        Matrix<double>.Create(rows, columns, (i, j) =>
            i >= row && i < row + block.Rows && j >= column && j < column + block.Columns
                ? block[i - row, j - column]
                : 0);

    internal static Matrix<double> RandomMatrix(int rows, int columns, Random random) =>
        Matrix<double>.Create(rows, columns, (_, _) => 2 * random.NextDouble() - 1);

    internal static Matrix<double> RandomCovariance(int size, Random random)
    {
        var root = RandomMatrix(size, size + 1, random);

        return root * root.Transpose();
    }
}
