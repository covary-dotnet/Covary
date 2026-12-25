using Covary.Site.Shared.Maths;

namespace Covary.Site.Tests.Shared.Maths;

public class CommentMathsTests
{
    [Theory]
    [InlineData(
        @"$e^{-(x - \mu)^2 / 2\sigma^2} / \sqrt{2\pi\sigma^2}$",
        "e^(-(x - mu)^2 / 2 sigma^2) / sqrt(2 pi sigma^2)")]
    [InlineData(@"half is $\tfrac{1}{2}$, not $\frac{2}{\sqrt{\pi}}$", "half is 1/2, not 2/(sqrt(pi))")]
    [InlineData(@"$\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$", "[2, 1; 1, 3]")]
    [InlineData(@"$x \sim \mathrm{Beta}(a, b)$", "x ~ Beta(a, b)")]
    [InlineData(@"$z = (x - \bar{x}) / s$ and $J_\nu$", "z = (x - xbar) / s and J_nu")]
    [InlineData(@"$\binom{n}{k}$ and $\sqrt{3}$", "(n choose k) and sqrt(3)")]
    public void ToText_WhenThereIsMaths_ReadsAsWords(string comment, string expected) =>
        Assert.Equal(expected, CommentMaths.ToText(comment));
}
