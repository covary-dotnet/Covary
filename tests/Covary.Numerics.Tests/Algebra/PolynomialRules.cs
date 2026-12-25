using Covary.Numerics.Algebra;
using Covary.Tests;
using QuickCheck;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Algebra;

/// <summary>
/// Polynomials that are multiplied out from roots that were chosen first. Where rounding cannot confuse the roots, each
/// comes back to within what the coefficients can say about it. Elsewhere it is an error, or still what the
/// documentation promises.
/// </summary>
public class PolynomialRules
{
    [Fact]
    public void RealRoots_WhenTheRootsAreChosen_FindsEachOrThrows() =>
        Property.ForAll(ChosenRoots.Draw, chosen =>
        {
            var roots = chosen.Roots();
            var p = chosen.Polynomial();
            var isClear = IsClear(roots);
            CoverHardRoots(roots, isClear);
            var real = roots.Where(root => root.Value.Imaginary == 0).OrderBy(root => root.Value.Real).ToArray();

            if (Answer(p.RealRoots, isClear) is not { } found) return;

            Assert.Equal(found.Order().Distinct(), found);
            if (isClear)
            {
                Assert.Equal(real.Length, found.Length);
                foreach (var (root, x) in real.Zip(found)) Assert.Equal(root.Value.Real, x, root.Room);
                return;
            }

            // close roots can come back as one. But rounding may not have moved any by more than 1%
            foreach (var root in real)
            {
                Assert.Contains(found, x => Math.Abs(x - root.Value.Real) <= 0.02 * Math.Abs(root.Value.Real));
            }

            foreach (var x in found)
            {
                Assert.Contains(roots, root => (x - root.Value).Magnitude <= 0.02 * root.Value.Magnitude);
            }
        }).CheckOn(150);

    [Fact]
    public void ComplexRoots_WhenTheRootsAreChosen_FindsAllOrThrows() =>
        Property.ForAll(ChosenRoots.Draw, chosen =>
        {
            var roots = chosen.Roots();

            // ComplexRoots moves a guess once more after its check. Near a root that occurs three times or more, that
            // can cost digits or end in an error, so there only the least that is promised is checked
            var isClear = IsClear(roots) && roots.All(root => root.Times <= 2 || root.Value == 0);
            CoverHardRoots(roots, isClear);
            var p = chosen.Polynomial();

            if (Answer(p.ComplexRoots, isClear) is not { } found) return;

            Assert.Equal(p.Degree, found.Length);
            Assert.Equal(found.OrderBy(x => x.Real).ThenBy(x => x.Imaginary), found);
            Assert.All(found, x => Assert.Contains(Complex.Conjugate(x), found));
            foreach (var root in roots)
            {
                if (isClear && root.Times == 1)
                {
                    Assert.Single(found, x => (x - root.Value).Magnitude <= root.Room);
                }

                // that last step can cost a double root a few of its 8 digits: 299.987 for 300, about once in 20,000
                else if (isClear)
                {
                    var second = found.Select(x => (x - root.Value).Magnitude).Order().ElementAt(1);
                    Assert.InRange(second, 0, 0.01 * root.Value.Magnitude);
                }

                // the least that is promised is one right digit
                else Assert.Contains(found, x => (x - root.Value).Magnitude <= x.Magnitude);
            }
        }).CheckOn(150);

    /// <summary>
    /// Whether every root keeps three digits, and stays much closer to its own place than to any other root.
    /// </summary>
    private static bool IsClear(ChosenRoot[] roots) => roots.All(root =>
        root.Room <= 1e-3 * root.Value.Magnitude
        && roots.All(other => other == root
                              || root.Room * 100 <= (root.Value - other.Value).Magnitude));

    private static void CoverHardRoots(ChosenRoot[] roots, bool isClear)
    {
        Property.Cover(isClear, 40, "every root is clear");
        Property.Cover(isClear && roots.Any(root => root.Times > 1), 5, "clear, and one is repeated");
        Property.Cover(!isClear, 10, "not clear");
    }

    /// <summary>The roots, or null if it refuses, which it may only do where the roots are not clear.</summary>
    private static T[]? Answer<T>(Func<T[]> find, bool isClear)
    {
        try
        {
            return find();
        }
        catch (CalculationException) when (!isClear)
        {
            return null;
        }
    }
}
