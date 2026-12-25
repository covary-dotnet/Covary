namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// How far the value of an answer can still be above the lowest one, from its shadow prices alone. It is a judge beside
/// <see cref="OptimalityJudge"/>: that one looks at the last digits of each slope, and this one at what all of them can
/// win together.
/// </summary>
/// <remarks>
/// With s = H x + c - A^T y, any z within the limits has value(x) - value(z) at most
/// y . (A x - b) + s . (x - z), as the value lies above its tangent. Where s is above 0 the most is won with z on its
/// lower limit, and where it is below 0 on its upper one. So a position with prices proves a bound, and nothing about
/// how either was found matters.
/// </remarks>
internal static class QuadraticGap
{
    /// <summary>
    /// The most that the value can fall, as a share of the terms that it has where every input is as large as reach.
    /// </summary>
    /// <param name="reach">How far an input without a limit may go to win something.</param>
    public static double Of(QuadraticCase program, double[] x, double[] prices, double reach)
    {
        Exact gap = 0;
        for (var k = 0; k < prices.Length; k++)
        {
            if (prices[k] == 0) continue;
            var limit = prices[k] > 0 ? program.Rows[k].Lower : program.Rows[k].Upper;
            gap += Exact.Abs(prices[k] * (SumOf(program.Rows[k], x) - limit));
        }

        var terms = 0.0;
        for (var j = 0; j < x.Length; j++)
        {
            Exact slope = program.Costs[j];
            for (var i = 0; i < x.Length; i++) slope += (Exact)program.Hessian[j][i] * x[i];
            for (var k = 0; k < prices.Length; k++) slope -= (Exact)prices[k] * program.Rows[k].Factors[j];

            var end = slope.Sign > 0 ? program.Lower[j] : program.Upper[j];
            if (double.IsInfinity(end)) end = Math.CopySign(reach, end);
            gap += Exact.Abs(slope * ((Exact)x[j] - end));
            terms += reach * (Math.Abs(program.Costs[j]) + reach * program.Hessian[j].Sum(Math.Abs));
        }

        return gap.Sign == 0 ? 0 : gap.ToDouble() / terms;
    }

    /// <summary>a . x, without rounding.</summary>
    public static Exact SumOf(Row row, double[] x) => row.Factors
        .Zip(x, (factor, at) => (Exact)factor * at).Aggregate((Exact)0, (sum, term) => sum + term);
}
