namespace Covary.Numerics.Statistics;

/// <summary>
/// How surprising some values would be under a null hypothesis, such as "the two groups have the same mean".
/// </summary>
/// <param name="Statistic">The number that the test is based on, such as $t$ or $\chi^2$.</param>
/// <param name="PValue">The probability of a statistic at least this extreme if the null hypothesis is true.</param>
/// <remarks>
/// The p-value is not the probability that the null hypothesis is true. A large one does not show that nothing differs,
/// because the samples may be too small to tell. A small one does not show that the difference is large. Of 20 tests of
/// true null hypotheses, one has a p-value of 0.05 or less on average, so see <see cref="MultipleTesting"/>.
/// </remarks>
public record HypothesisTestResult(double Statistic, double PValue);

/// <summary>The result of a test that compares its statistic with a well-known distribution.</summary>
/// <param name="Statistic">The number that the test is based on, such as $t$ or $\chi^2$.</param>
/// <param name="PValue">The probability of a statistic at least this extreme if the null hypothesis is true.</param>
/// <param name="NullDistribution">
/// The distribution that the test compares the statistic with. If the null hypothesis is true, the statistic has it, or
/// nearly: see the remarks of each test. It has what a report needs, such as the 17.8 degrees of freedom in
/// $t(17.8) = 2.86$, $p = 0.01$.
/// </param>
/// <remarks>Read the p-value as <see cref="HypothesisTestResult"/> says.</remarks>
public sealed record HypothesisTestResult<TDistribution>(
    double Statistic, double PValue, TDistribution NullDistribution) : HypothesisTestResult(Statistic, PValue);
