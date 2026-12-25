using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>
/// The filter and the smoother go from step to step. All states and readings together are one large normal
/// distribution, so the same answers come from that at once, in exact fractions.
/// </summary>
/// <remarks>
/// They find a wrong formula, and hardly ever a lost digit: the tolerance has to allow for what rounding can take from
/// the hardest models. The tests named KeepsItsDigits look for that.
/// </remarks>
public class KalmanRules
{
    [Fact]
    public void Filter_ForAnyModel_IsTheNormalDistributionGivenTheReadings() =>
        Property.ForAll(KalmanModel.Draw, Generate.Boolean(), (model, asFunctions) =>
        {
            CoverHardCases(model);
            Property.Cover(asFunctions, 30, "functions in place of matrices");
            var expected = model.GivenAllReadings();
            if (IsRefused(expected.StartRatio, () => Follow(model, asFunctions))) return;

            var filter = Follow(model, asFunctions);

            AssertState(expected, model.Steps.Length, filter.Mean, filter.Covariance);
            if (model.Steps.All(step => step.Reading.Length == 0)) return; // LastSquare is NaN then
            var (logLikelihood, lastSquare, share) = (expected.LogLikelihood, expected.LastSquare, expected.Rounding);
            Assert.Equal(logLikelihood, filter.LogLikelihood, share * (1 + Math.Abs(logLikelihood)));
            Assert.Equal(lastSquare, filter.NormalizedInnovationSquared, share * (1 + lastSquare));
        }).CheckOn(25);

    [Fact]
    public void Smoother_ForAnyModel_IsTheNormalDistributionGivenAllReadings() =>
        Property.ForAll(KalmanModel.Draw, drawn =>
        {
            // KalmanSmoother takes no functions, and so no push
            var model = drawn with
            {
                Steps = [.. drawn.Steps.Select(step => step with { Push = new double[step.Push.Length] })]
            };
            CoverHardCases(model);
            var expected = model.GivenAllReadings();
            if (IsRefused(expected.StartRatio, () => Smooth(model))) return;

            var states = Smooth(model);

            Assert.Equal(expected.States.Length, states.Length);
            for (var time = 0; time < states.Length; time++)
                AssertState(expected, time, states[time].Mean, states[time].Covariance);
        }).CheckOn(25);

    private static KalmanFilter Follow(KalmanModel model, bool asFunctions)
    {
        var filter = new KalmanFilter(model.Mean, KalmanModel.Covariance(model.Start));
        foreach (var step in model.Steps)
        {
            // the tangent of a straight line is the line itself, so the extended filter is exact here
            var noise = KalmanModel.Covariance(step.Noise);
            if (asFunctions || step.Push.Any(push => push != 0))
                filter.Predict(x => Line(step.Transition, x, step.Push), noise);
            else filter.Predict(Matrix<double>.From(step.Transition), noise);

            if (step.Reading.Length == 0) continue;
            var errors = KalmanModel.Covariance(step.Error);
            // a function is refused if its derivatives are all 0, as it does not say which way to move
            if (asFunctions && step.Observation.All(row => row.Any(factor => factor != 0)))
                filter.Update(step.Reading, x => Line(step.Observation, x, new double[step.Reading.Length]), errors);
            else filter.Update(step.Reading, Matrix<double>.From(step.Observation), errors);
        }

        return filter;
    }

    private static (Vector<double> Mean, Matrix<double> Covariance)[] Smooth(KalmanModel model)
    {
        var smoother = new KalmanSmoother(model.Mean, KalmanModel.Covariance(model.Start));
        foreach (var step in model.Steps)
        {
            smoother.Predict(Matrix<double>.From(step.Transition), KalmanModel.Covariance(step.Noise));
            if (step.Reading.Length == 0) continue;
            smoother.Update(step.Reading, Matrix<double>.From(step.Observation), KalmanModel.Covariance(step.Error));
        }

        return smoother.Smooth();
    }

    /// <summary>Each row times x, plus its constant.</summary>
    private static Vector<Dual> Line(double[][] rows, Vector<Dual> x, double[] constants) =>
        Vector<Dual>.Create(rows.Length, i =>
            rows[i].Select((factor, j) => factor * x[j]).Aggregate((Dual)constants[i], (sum, term) => sum + term));

    private static void CoverHardCases(KalmanModel model)
    {
        Property.Cover(model.Steps.Any(step => step.Reading.Length == 0), 20, "a time without a reading");
        Property.Cover(model.Steps.Any(step => step.Reading.Length > 1), 40, "readings with errors in common");
        var hasCertainStep = model.Steps.Any(step => step.Noise.All(row => row.All(x => x == 0)));
        Property.Cover(hasCertainStep, 40, "a step without noise");
    }

    /// <summary>
    /// The remarks refuse a start more than 1e12 times as vague as a reading, and the filter has to answer below that.
    /// </summary>
    private static bool IsRefused(double startRatio, Action follow)
    {
        Property.Cover(startRatio > 1e12, 2, "a start that is too vague");
        Property.Assume(startRatio is < 0.999e12 or > 1.001e12); // rounding decides there
        if (startRatio < 1e12) return false;

        Assert.StartsWith("The start expects", Assert.Throws<CalculationException>(follow).Message);
        return true;
    }

    private static void AssertState(
        KalmanModel.Answer answer, int time, Vector<double> mean, Matrix<double> covariance)
    {
        var (expectedMean, expectedCovariance, sizes) = answer.States[time];
        var share = answer.Rounding;
        for (var i = 0; i < mean.Length; i++)
        {
            // terms that cancel leave a share of their size. Where nothing else is left, a later reading takes that
            // for a variance, and moves the mean by it
            var deviation = Math.Sqrt(expectedCovariance[i][i]);
            var left = 1e-14 * sizes[i] * Math.Sqrt(1 + answer.TermRatio);
            var room = (share * deviation + left) * (1 + Math.Sqrt(answer.Squares));
            Assert.Equal(expectedMean[i], mean[i], 1e-13 * sizes[i] + room);

            for (var j = 0; j < mean.Length; j++)
            {
                var product = deviation * Math.Sqrt(expectedCovariance[j][j]);
                Assert.Equal(expectedCovariance[i][j], covariance[i, j], share * product + left * sizes[j]);
            }
        }
    }
}
