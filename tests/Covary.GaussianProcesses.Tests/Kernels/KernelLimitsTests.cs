using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.GaussianProcesses.Tests.Kernels;

/// <summary>Both sides of what a kernel may give, and of the settings that it takes.</summary>
public class KernelLimitsTests
{
    [Fact]
    public void Fit_WhenAKernelIsAlmostSymmetric_AllowsHalfOfTheDigits()
    {
        foreach (var (width, height) in UnitPairs)
        {
            // the curve has a deviation of 1 at x = 1 and of 1000 at x = 1000, with a correlation of 0.5
            // y = (K + 0.1 * I) * (1, 0) = (1.1, 500), so the curve is K * (1, 0) = (1, 500)
            double[] Fit(double difference)
            {
                var kernel = new FunctionKernel((a, b) =>
                    height * height * (a / width) * (b / width) * (a == b ? 1 : a < b ? 0.5 + difference : 0.5));
                var posterior = new GaussianProcess(kernel, 0.1 * height * height)
                    .Fit([width, 1000 * width], [1.1 * height, 500 * height]);

                return [posterior.Predict(width).Mean / height, posterior.Predict(1000 * width).Mean / height];
            }

            foreach (var difference in new[] { 0, 1.4e-8, -1.4e-8 })
            {
                var curve = Fit(difference);
                Assert.Equal(1, curve[0], 1e-4);
                Assert.Equal(500, curve[1], 1e-4);
            }

            Assert.Throws<CalculationException>(() => Fit(1.6e-8));
            Assert.Throws<CalculationException>(() => Fit(-1.6e-8));
        }
    }

    [Fact]
    public void Predictions_WhenACorrelationIsAboveOne_AnswerUpToTheirLimit()
    {
        foreach (var height in Units)
        {
            // for a correlation of 1 + c, the reading at 0 leaves 1 - (1 + c)^2, about -2c, of the variance at 1
            GaussianProcess Model(double c) => new(
                new FunctionKernel((a, b) => height * height * (a == b ? 1 : 1 + c)), noiseVariance: 0);
            Prediction Single(double c) => Model(c).Fit([0], [height]).Predict(1);
            Vector<double> Joint(double c) => Model(c).Fit([0], [height]).PredictJoint([1]).Mean;
            Matrix<double> Prior(double c) => Model(c).Prior([0, 1]).Covariance;

            Assert.Equal(1, Single(4.9e-4).Mean / height, 1e-3);
            Assert.Equal(0, Single(4.9e-4).Variance);
            Assert.Throws<CalculationException>(() => Single(5.1e-4));

            Assert.Equal(1, Joint(4e-12)[0] / height, 1e-11);
            Assert.Throws<CalculationException>(() => Joint(6e-12));

            Assert.Equal(1, Prior(4e-12)[0, 1] / (height * height), 1e-11);
            Assert.Throws<CalculationException>(() => Prior(6e-12));
        }
    }

    [Theory]
    [MemberData(nameof(KernelSettingsTests.Settings), MemberType = typeof(KernelSettingsTests))]
    public void Constructor_ForSettingsOfAnySize_TakesAllThatAreAboveZero(string name, Func<double, Kernel> create)
    {
        foreach (var value in new[] { double.Epsilon, 1e-6, 1, 1e6, double.MaxValue })
        {
            Assert.Contains(Math.Log(value), create(value).LogSettings.ToArray());
            Assert.Throws<ArgumentOutOfRangeException>(name, () => create(-value));
        }
    }

    [Fact]
    public void WithLogSettings_WhenASettingLeavesTheRangeOfADouble_Throws()
    {
        // the largest double is exp(709.78), and the smallest above 0 is exp(-744.44). Half of that still rounds up
        var model = new GaussianProcess(new Rbf(1, 1), noiseVariance: 1);
        foreach (var setting in new[] { 0, 1, 2 })
        {
            double Set(double log)
            {
                var logs = new Vector<double>(3);
                logs[setting] = log;
                var changed = model.WithLogSettings(logs);
                var kernel = (Rbf)changed.Kernel;

                return setting switch
                {
                    0 => kernel.LengthScales[0],
                    1 => kernel.Variance,
                    _ => changed.NoiseVariance
                };
            }

            Assert.Equal(double.Epsilon, Set(-744.5));
            Assert.Equal(1e6, Set(Math.Log(1e6)), 1e-8);
            Assert.InRange(Set(709.7), 1e308, double.MaxValue);
            Assert.Throws<ArgumentOutOfRangeException>(() => Set(-745.2));
            Assert.Throws<ArgumentOutOfRangeException>(() => Set(709.8));
        }
    }
}
