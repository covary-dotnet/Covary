using System.Numerics;

namespace Covary.Numerics.Arithmetic;

/// <summary>
/// Number theory and counting: common divisors and multiples, prime numbers, factorials $n!$, permutations, and
/// combinations $\binom{n}{k}$.
/// </summary>
public static class WholeNumbers
{
    /// <summary>
    /// The largest whole number that divides both $a$ and $b$, also called the highest common factor. For 0 and 0 it is
    /// 0.
    /// </summary>
    public static BigInteger GreatestCommonDivisor(BigInteger a, BigInteger b)
    {
        // Euclid's algorithm: whatever divides both a and b also divides the remainder a % b
        // (48, 18) -> (18, 12) -> (12, 6) -> (6, 0), so the answer is 6
        while (!b.IsZero)
        {
            (a, b) = (b, a % b);
        }

        return BigInteger.Abs(a);
    }

    /// <summary>
    /// The smallest whole number above 0 that both $a$ and $b$ divide, also called the lowest common multiple. If $a$
    /// or $b$ is 0 it is 0.
    /// </summary>
    public static BigInteger LeastCommonMultiple(BigInteger a, BigInteger b)
    {
        // the only multiple of 0 is 0
        if (a.IsZero || b.IsZero) return 0;

        // 12 = 6 * 2 and 18 = 6 * 3, so 12 * 18 has the shared 6 in it twice. Once is enough: 12 / 6 * 18 = 36
        return BigInteger.Abs(a / GreatestCommonDivisor(a, b) * b);
    }

    /// <summary>
    /// Whether the number is a prime: above 1, and divisible only by 1 and itself. It uses trial division, so the time
    /// grows with the square root of the number.
    /// </summary>
    public static bool IsPrime(long number)
    {
        // 1 is left out so that a number has only one list of prime factors: 6 = 2 * 3, and not also 1 * 2 * 3
        if (number < 2) return false;

        // divisors come in pairs: 36 = 2 * 18 = 3 * 12 = 4 * 9 = 6 * 6. Two numbers above 6 multiply to more than 36,
        // so one of each pair is at most 6, the square root, and there is no need to look further
        // divisor <= number / divisor means divisor^2 <= number, but the square could be too large for a long
        for (long divisor = 2; divisor <= number / divisor; divisor++)
        {
            if (number % divisor == 0) return false;
        }

        return true;
    }

    /// <summary>
    /// The primes that multiply to the number, smallest first: $360 = 2^3 \cdot 3^2 \cdot 5$ gives 2, 2, 2, 3, 3, 5.
    /// For 1 there are none, and below 1 it throws. At worst it takes as long as IsPrime.
    /// </summary>
    public static long[] PrimeFactors(long number)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(number, 1);

        // divide by 2 as often as possible, then by 3 and so on: 360 -> 180 -> 90 -> 45 -> 15 -> 5
        // 4 never divides what is left, because both of its 2s have already gone
        var factors = new List<long>();
        var rest = number;
        for (long divisor = 2; divisor <= rest / divisor; divisor++)
        {
            while (rest % divisor == 0)
            {
                factors.Add(divisor);
                rest /= divisor;
            }
        }

        // nothing up to its square root divides what is left, so it is 1 or a prime
        if (rest > 1) factors.Add(rest);

        return factors.ToArray();
    }

    /// <summary>
    /// The primes up to and including the limit, so 10 gives 2, 3, 5, 7. Below 2 there are none.
    /// A limit of 100 million takes about 200 MB: one byte for each number, and the list of primes.
    /// </summary>
    public static int[] PrimesUpTo(int limit)
    {
        if (limit < 2) return [];

        // the sieve of Eratosthenes: a number that no smaller prime crossed out is a prime, so cross out its multiples
        // up to 20, 2 crosses out 4, 6, 8, ..., 20 and 3 crosses out 9, 12, 15, 18
        // that leaves 2, 3, 5, 7, 11, 13, 17, 19
        var crossedOut = new bool[limit + 1];
        var primes = new List<int>();
        for (var number = 2; number <= limit; number++)
        {
            if (crossedOut[number]) continue;

            primes.Add(number);

            // start at the square, because 2 and 3 have already crossed out 5 * 2, 5 * 3 and 5 * 4
            // the square of a large int only fits in a long
            for (var multiple = (long)number * number; multiple <= limit; multiple += number)
            {
                crossedOut[multiple] = true;
            }
        }

        return primes.ToArray();
    }

    /// <summary>
    /// The number of orders that all the items can be put in, written $5! = 5 \cdot 4 \cdot 3 \cdot 2 \cdot 1 = 120$.
    /// There is one way to put nothing in order, so $0!$ is 1.
    /// </summary>
    public static BigInteger Factorial(int items) => Permutations(items, items);

    /// <summary>
    /// The number of ways to choose some of the items when order matters, such as first, second and third in a race.
    /// For $n$ items and $r$ chosen it is $n! / (n - r)!$, also written nPr. Choosing more than there are is
    /// impossible, so it gives 0.
    /// </summary>
    public static BigInteger Permutations(int items, int chosen)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(items);
        ArgumentOutOfRangeException.ThrowIfNegative(chosen);
        if (chosen > items) return 0;

        // choose 2 of A, B, C, D: any of 4 can be first, and each of those leaves 3 for second, so 4 * 3 = 12
        // AB AC AD, BA BC BD, CA CB CD, DA DB DC
        var count = BigInteger.One;
        for (var used = 0; used < chosen; used++)
        {
            count *= items - used;
        }

        return count;
    }

    /// <summary>
    /// The number of ways to choose some of the items when order does not matter, such as a hand of cards. For $n$
    /// items and $r$ chosen it is $\binom{n}{r} = n! / (r!(n - r)!)$, also written nCr, "n choose r" or the binomial
    /// coefficient. Choosing more than there are gives 0.
    /// </summary>
    public static BigInteger Combinations(int items, int chosen)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(items);
        ArgumentOutOfRangeException.ThrowIfNegative(chosen);
        if (chosen > items) return 0;

        // choosing what to take also chooses what to leave, so count whichever is fewer
        var fewer = Math.Min(chosen, items - chosen);

        // combinations = permutations / chosen!, as each group is there once for every order it can be put in
        // choose 2 of A, B, C, D: the 12 permutations have both AB and BA, so 12 / 2! = 6: AB AC AD BC BD CD
        // go up one size at a time: each of the 6 pairs can take 2 more items, and ABC comes from AB, AC and BC,
        // so every group of 3 is made 3 times: 6 * 2 / 3 = 4. Each count is a number of groups, so it is always whole
        var count = BigInteger.One;
        for (var size = 1; size <= fewer; size++)
        {
            count = count * (items - size + 1) / size;
        }

        return count;
    }
}
