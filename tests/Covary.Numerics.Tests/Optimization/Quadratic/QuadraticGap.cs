namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// How far the value of an answer can still be above the lowest one, from its shadow prices alone. It is a judge beside
/// <see cref="OptimalityJudge"/>: that one looks at each slope, and this one at what all of them can win together.
/// </summary>
/// <remarks>
/// With s = H x + c - A^T y, any z within the limits has value(x) - value(z) at most
/// y . (A x - b) + s . (x - z), as the value lies above its tangent. Where s is above 0 the most is won with z on its
/// lower limit, and where it is below 0 on its upper one. So a position with prices proves a bound, and nothing about
/// how either was found matters.
/// </remarks>
internal static class QuadraticGap
{
    /// <summary>The most that the value can fall, as a share of the terms of the value.</summary>
    /// <param name="reach">How far an input without a limit may go to win something.</param>
    public static double Of(QuadraticCase program, double[] x, double[] prices, double reach)
    {
        Exact gap = 0;
        for (var k = 0; k < prices.Length; k++)
        {
            var row = program.Rows[k];
            Exact sum = 0;
            for (var j = 0; j < x.Length; j++) sum += (Exact)row.Factors[j] * x[j];
            if (prices[k] != 0) gap += Exact.Abs(prices[k] * (sum - (prices[k] > 0 ? row.Lower : row.Upper)));
        }

        var terms = 0.0;
        for (var j = 0; j < x.Length; j++)
        {
            Exact slope = program.Costs[j];
            var size = Math.Abs(program.Costs[j]);
            for (var i = 0; i < x.Length; i++)
            {
                slope += (Exact)program.Hessian[j][i] * x[i];
                size += Math.Abs(program.Hessian[j][i]) * Math.Max(1, Math.Abs(x[i]));
            }

            for (var k = 0; k < prices.Length; k++) slope -= (Exact)prices[k] * program.Rows[k].Factors[j];

            var end = slope.Sign > 0 ? program.Lower[j] : program.Upper[j];
            if (double.IsInfinity(end)) end = Math.CopySign(reach, end);
            gap += Exact.Abs(slope * ((Exact)x[j] - end));
            terms += size * Math.Max(1, Math.Abs(x[j]));
        }

        return gap.ToDouble() / Math.Max(terms, double.Epsilon);
    }
}
