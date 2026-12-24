namespace Covary.GaussianProcesses.Tests;

public class StateMatrixTests
{
    [Fact]
    public void Condition_WhenOneNumberDecidesTheState_KeepsItsDigits()
    {
        // A = u * u^T, so (A^-1 + B)^-1 is A / (1 + u . (B * u)) = A / (1 + 0.49e12 + 0.01 + 0.09)
        double[] u = [0.7, 0.1, 0.3];
        var (a, b) = (new StateMatrix(3, 3), StateMatrix.Identity(3));
        for (var i = 0; i < 3; i++)
        {
            for (var j = 0; j < 3; j++) a[i, j] = u[i] * u[j];
        }

        b[0, 0] = 1e12;

        var left = StateMatrix.Condition(a, b);

        // rounding leaves about 1e-17 of the second and third number. Taken for a variance, that is off by 2e-5
        Assert.Equal(1, left[2, 2] / (0.09 / (1.1 + 0.49e12)), precision: 12);
    }

    [Fact]
    public void Condition_WhenTheNumbersAreNearlyEqual_KeepsTheirDifference()
    {
        // the second number is the first and a little more, of variance 1e-12. The first gets known with precision 1e14
        var (a, b) = (new StateMatrix(2, 2), new StateMatrix(2, 2));
        (a[0, 0], a[0, 1], a[1, 0], a[1, 1]) = (1, 1, 1, 1 + 1e-12);
        b[0, 0] = 1e14;

        var left = StateMatrix.Condition(a, b);

        // so what is left of the second is that little more, and 1 / (1 + 1e14) of the first
        Assert.Equal(1, left[1, 1] / (a[1, 1] - 1 + 1 / (1 + 1e14)), precision: 9);
    }
}
