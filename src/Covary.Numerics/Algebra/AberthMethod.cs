using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Algebra;

/// <summary>
/// The Aberth-Ehrlich method, which starts with a guess at every root of a polynomial and improves them all together.
/// </summary>
internal static class AberthMethod
{
    /// <summary>All the roots of p, as real numbers and exact conjugate pairs. 0 must not be one of them.</summary>
    public static Complex[] Roots(Polynomial p)
    {
        // Newton's method steps by p / p', but could take every guess to the same root. So guess z_i uses
        // f(z) = p(z) / product_{j != i}(z - z_j), which is large near the other guesses and pushes it away from them
        // f' / f = p' / p - sum_{j != i}(1 / (z - z_j)), so its step f / f' is p / (p' - p * sum)
        var derivative = p.Derivative();
        var guesses = SpiralOfGuesses(p);

        // where the value at each guess first was so small that it could be only rounding
        var settled = new Complex?[p.Degree];
        var sweepsSinceSettled = 0;

        // far from every root p is close to c_n * z^n, and a Newton step of p / p' = z / n takes z to (1 - 1/n) * z
        // 100n of those make it e^100 = 1e43 times smaller. Usually 5 to 20 sweeps are enough
        for (var sweep = 0; sweep < 100 * p.Degree; sweep++)
        {
            var converged = true;
            for (var i = 0; i < p.Degree; i++)
            {
                var z = guesses[i];
                var size = Complex.Abs(ValueAt(p, z));
                var next = Step(p, derivative, guesses, i);

                if (size < RoundingAt(p, z))
                {
                    settled[i] ??= z;

                    // the value could be only rounding, so the step can be wrong too. Beside a repeated root p' is also
                    // close to 0, and it can go far: from 11 to 11.03 for (x - 11)^3 * (x - 16) * (x - 20)
                    if (!(Complex.Abs(ValueAt(p, next)) <= size)) continue;
                }
                else converged = false;

                guesses[i] = next;
            }

            // RoundingAt is a limit that few errors come near, so three more sweeps can gain digits for close roots
            if (!converged || sweepsSinceSettled++ < 3) continue;

            // the bound in RootWithoutDigits holds for any n points, but it is large if two are almost equal, as the
            // last steps can make them. Then ask it of the places where the guesses settled. The answer is still the
            // last places, which are closer. With a share of 1 for the settled ones too, 497 of 268,633 polynomials
            // with groups of roots came back with a wrong number at some place, and with 0.35 none did
            if (RootWithoutDigits(p, guesses, share: 1) is { } root
                && RootWithoutDigits(p, [.. settled.Select(z => z!.Value)], share: 0.35) is not null)
                throw new CalculationException(
                    $"Rounding could move the root near {root:G2} by a third of its size or more. A root is repeated " +
                    "too often, or the degree is too high");

            return InConjugatePairs(guesses);
        }

        throw new CalculationException($"The roots of this polynomial of degree {p.Degree} did not converge");
    }

    /// <summary>Where the method takes guess i next.</summary>
    private static Complex Step(Polynomial p, Polynomial derivative, Complex[] guesses, int i)
    {
        var z = guesses[i];
        var value = ValueAt(p, z);
        if (value == 0) return z;

        var repulsion = Complex.Zero;
        for (var j = 0; j < p.Degree; j++)
        {
            if (j != i) repulsion += 1 / (z - guesses[j]);
        }

        return z - value / (ValueAt(derivative, z) - value * repulsion);
    }

    /// <summary>A guess for each root, on a spiral from closer to 0 than any root to further out.</summary>
    private static Complex[] SpiralOfGuesses(Polynomial p)
    {
        var outer = p.RootLimit();
        if (!double.IsFinite(p.SizeOfTerms(outer)))
            throw new CalculationException(
                $"A root could be as large as {outer:G2}, and x^{p.Degree} is then too large for a double");

        // the roots of 3 + 2x + x^2 are 1 over the roots of 1 + 2x + 3x^2
        var inner = 1 / new Polynomial([.. p.Coefficients.ToArray().Reverse()]).RootLimit();

        // guesses on the real axis would stay on it, and never reach a complex root. Turning by the golden angle each
        // time never lands on the axis, and spreads the guesses evenly
        var goldenAngle = Math.PI * (3 - Math.Sqrt(5));
        var growth = Math.Pow(outer / inner, 1.0 / (p.Degree + 1));

        return Enumerable.Range(1, p.Degree)
            .Select(i => Complex.FromPolarCoordinates(inner * Math.Pow(growth, i), i * goldenAngle))
            .ToArray();
    }

    /// <summary>A root that rounding could move by this share of its size or more, or null if there is none.</summary>
    private static Complex? RootWithoutDigits(Polynomial p, Complex[] roots, double share)
    {
        // split p(x) / (c_n * product_j(x - z_j)) into partial fractions: 1 + sum_j(w_j / (x - z_j)), with
        // w_j = p(z_j) / (c_n * product_{k != j}(z_j - z_k))
        // at a true root x this is 0, so one of the n terms has a size of at least 1/n, and |x - z_j| <= n * |w_j|
        for (var j = 0; j < p.Degree; j++)
        {
            var z = roots[j];
            var product = Math.Abs(p.Coefficients[p.Degree]);
            for (var k = 0; k < p.Degree; k++)
            {
                if (k != j) product *= Complex.Abs(z - roots[k]);
            }

            var error = p.Degree * (Complex.Abs(ValueAt(p, z)) + RoundingAt(p, z)) / product;
            if (error >= share * Complex.Abs(z)) return z;
        }

        return null;
    }

    /// <summary>Makes each root real, or the exact conjugate of another.</summary>
    private static Complex[] InConjugatePairs(Complex[] roots)
    {
        // the coefficients are real, so the conjugate of a root is a root too. If the closest one to it is the root
        // itself, that root is real
        var left = roots.ToList();
        var pairs = new List<Complex>();
        while (left.Count > 0)
        {
            var root = left[^1];
            var conjugate = Complex.Conjugate(root);
            var partner = left.MinBy(other => Complex.Abs(other - conjugate));

            // for a real root, the mean of it and its conjugate is its real part
            var mean = (partner + conjugate) / 2;
            pairs.Add(mean);
            left.Remove(root);
            if (partner == root) continue;

            pairs.Add(Complex.Conjugate(mean));
            left.Remove(partner);
        }

        return pairs.ToArray();
    }

    /// <summary>p(z), by Horner's method.</summary>
    private static Complex ValueAt(Polynomial p, Complex z)
    {
        var value = Complex.Zero;
        for (var power = p.Degree; power >= 0; power--)
        {
            value = value * z + p.Coefficients[power];
        }

        return value;
    }

    /// <summary>The largest error that rounding can leave in ValueAt(p, z).</summary>
    private static double RoundingAt(Polynomial p, Complex z)
    {
        // a complex product is rounded by at most root(5) / 2 epsilon, and a sum by 1/2. That is below 2 for each power
        return 2 * p.Degree * Rounding.MachineEpsilon<double>() * p.SizeOfTerms(Complex.Abs(z));
    }
}
