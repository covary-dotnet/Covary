using Covary.Numerics.LinearAlgebra;
using QuickCheck;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// 2^Size times a matrix with Diagonal on its diagonal, and 2^Link times Above and Below on the two sides of it. The
/// unit of each axis is 2^Step times that of the one before.
/// </summary>
internal sealed record TridiagonalBlock(int Rows, int Diagonal, int Above, int Below, int Link, int Step, int Size)
{
    /// <summary>The unit of row i. Without units the two sides are equal, or opposite if a value is not real.</summary>
    public double Unit(int i) => Math.ScaleB(1, -Step * i);

    public double Entry(int i, int j) => Math.ScaleB(1, Size) * Unit(i) / Unit(j) * (j - i) switch
    {
        0 => Diagonal,
        1 => Math.ScaleB(Above, Link),
        -1 => Math.ScaleB(Below, Link),
        _ => 0
    };

    /// <summary>The power of 2 in the entries beside the diagonal. A block of one row has none.</summary>
    internal int SmallestPower => Rows == 1 ? 0 : Link + Size;

    /// <summary>Diagonal + 2 * root(Above * Below) * cos(k * pi / (Rows + 1)), for k from 1 to Rows.</summary>
    public IEnumerable<Complex> Values() => Enumerable.Range(1, Rows).Select(k => Math.ScaleB(1, Size)
        * (Diagonal + Math.ScaleB(2, Link) * Complex.Sqrt(Above * Below) * double.CosPi(k / (Rows + 1.0))));

    /// <summary>The largest that a value can be, without the signs.</summary>
    internal double Largest => Math.ScaleB(
        Math.Abs(Diagonal) + (Rows == 1 ? 0 : Math.ScaleB(2, Link) * Math.Sqrt(Math.Abs(Above * Below))), Size);
}

/// <summary>
/// Blocks on the diagonal, joined by whole numbers on one side of it only, so that the eigenvalues are those of the
/// blocks. Turns says which block gives the next axis, and with [0, 1] the axes of two blocks alternate.
/// </summary>
internal sealed record JoinedBlocks(TridiagonalBlock[] Blocks, int[] Joins, int[] Turns)
{
    private static Generator<int> Digit { get; } = Generate.Between(-9, 9);

    private static Generator<int> Link { get; } =
        Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-40, 0)));

    // 2^-54 is about 6e-17, so a small block can look like the rounding of a large one. Often two are equally small
    private static Generator<int> Size { get; } = Generate.Frequency(
        (2, Generate.Constant(0)), (1, Generate.Constant(-60)), (1, Generate.Between(-66, 0)));

    public static Generator<JoinedBlocks> Draw { get; } = Generate.Build(
        Generate.Frequency((2, WithEqualSides), (1, WithoutDiagonal), (1, WithLessBelow)).Array(1, 4),
        Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-3, 3))).Array(1, 7),
        Generate.Between(0, 3).Array(1, 7),
        (blocks, joins, turns) => new JoinedBlocks(blocks, joins, turns));

    // of any length, and with a diagonal that can be huge beside the rest
    private static Generator<TridiagonalBlock> WithEqualSides =>
        from rows in Generate.Frequency((6, Generate.Between(1, 5)), (1, Generate.Between(1, 40)))
        from diagonal in Digit
        from thousands in Generate.Frequency((3, Generate.Constant(1)), (1, Generate.Constant(1000)))
        from above in Generate.Between(1, 9)
        from sign in Generate.Elements(1, -1)
        from link in Link
        from size in Size
        select new TridiagonalBlock(rows, diagonal * thousands, above, sign * above, link, 0, size);

    private static Generator<TridiagonalBlock> WithoutDiagonal =>
        from rows in Generate.Between(1, 8)
        from above in Generate.Between(1, 9)
        from below in Generate.Between(1, 9)
        from sign in Generate.Elements(1, -1)
        from step in Generate.Between(-26, 26)
        from size in Size
        select new TridiagonalBlock(rows, 0, above, sign * below, 0, step, size);

    // Eigen finds the units from the sizes of the rows and columns, and a diagonal can hide them. It still gets these
    // right. With larger steps, less above or a negative product it can lose more digits than the rule allows
    private static Generator<TridiagonalBlock> WithLessBelow =>
        from rows in Generate.Between(1, 12)
        from diagonal in Digit
        from above in Generate.Between(1, 9)
        from below in Generate.Between(1, 9)
        from link in Link
        from step in Generate.Between(2, 8)
        from size in Size
        select new TridiagonalBlock(rows, diagonal, above, below, link, step, size);

    /// <summary>The block of each row of A, and which of its rows that is.</summary>
    internal (int Block, int Row)[] Places { get; } = TakeTurns(Blocks, Turns);

    private static (int Block, int Row)[] TakeTurns(TridiagonalBlock[] blocks, int[] turns)
    {
        var places = new (int Block, int Row)[blocks.Sum(block => block.Rows)];
        var taken = new int[blocks.Length];
        for (var i = 0; i < places.Length; i++)
        {
            // if that block has no rows left, it is the turn of the next one that has
            var b = turns[i % turns.Length] % blocks.Length;
            while (taken[b] == blocks[b].Rows) b = (b + 1) % blocks.Length;
            places[i] = (b, taken[b]++);
        }

        return places;
    }

    public Matrix<double> A() => Matrix<double>.Create(Places.Length, Places.Length, (i, j) =>
    {
        var ((p, row), (q, column)) = (Places[i], Places[j]);
        return p == q ? Blocks[p].Entry(row, column) : p < q ? Join(p, q, 3 * row + column) : 0;
    });

    // Eigen reads the units of the axes off the lengths of the rows and columns, and a join adds to those. So a join
    // that is much larger than what holds a block together, or beside units, can cost half of the digits
    private double Join(int p, int q, int k) => Blocks[p].Step != 0 || Blocks[q].Step != 0
        ? 0
        : Math.ScaleB(Joins[k % Joins.Length], Blocks.Min(block => block.SmallestPower));

    internal double LargestJoin(int p, int q) => Joins.Select((_, k) => Math.Abs(Join(p, q, k))).Max();
}
