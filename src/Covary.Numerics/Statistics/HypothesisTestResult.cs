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
/// A p-value of 0 is usually one that is too small for a double, and not proof.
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

/// <summary>The result of a rank or Kolmogorov-Smirnov test that has more than one way to its p-value.</summary>
/// <param name="Statistic">The number that the test is based on, such as U or tau.</param>
/// <param name="PValue">The probability of a statistic at least this extreme if the null hypothesis is true.</param>
/// <param name="Method">How the test got the p-value. To choose it yourself, pass it to the test.</param>
/// <remarks>Read the p-value as <see cref="HypothesisTestResult"/> says.</remarks>
public sealed record NonparametricTestResult(
    double Statistic, double PValue, PValueMethod Method) : HypothesisTestResult(Statistic, PValue);

/// <summary>How a test gets its p-value.</summary>
public enum PValueMethod
{
    /// <summary>
    /// The true probability, apart from rounding. It takes longer, so each test has a size beyond which it throws.
    /// </summary>
    Exact,

    /// <summary>
    /// From the distribution that the statistic comes close to for many values, such as a normal curve. A small p-value
    /// can be far off for few values, or if only one of two groups is small.
    /// </summary>
    Asymptotic,

    /// <summary>
    /// From random shuffles, so it is never less than $1 / (n + 1)$ for $n$ shuffles. Only Kendall has it.
    /// </summary>
    Permutation,
}
