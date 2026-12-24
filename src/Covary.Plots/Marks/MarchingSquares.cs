using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>Finds lines of equal height on a grid by looking at one square cell at a time.</summary>
internal static class MarchingSquares
{
    /// <summary>Follows each round height between the lowest and the highest.</summary>
    public static ContourLine[] Lines(HeightGrid grid)
    {
        // a line separates higher ground from lower, so there is none at the very lowest or highest height
        // a level of 6 * 0.1 = 0.6000000000000001 is still the very lowest if the ground starts at 0.6
        var rounding = grid.Range.Rounding;
        var levels = TickGenerator.Between(grid.Range)
            .Where(level => level.Value > grid.Range.Min + rounding && level.Value < grid.Range.Max - rounding);

        return [.. levels.Select(level => Line(level, grid))];
    }

    private static ContourLine Line(Tick level, HeightGrid grid)
    {
        var pieces = new List<ContourPiece>();
        (double X, double Y)? labelAt = null;
        var flattest = double.PositiveInfinity;

        for (var column = 0; column < HeightGrid.Cells; column++)
        {
            for (var row = 0; row < HeightGrid.Cells; row++)
            {
                var found = CrossCell(level.Value, grid, column, row);
                pieces.AddRange(found);

                if (found.Length == 0 || IsNearEdge(column) || IsNearEdge(row)) continue;

                // neighbouring lines are furthest apart where the ground is flattest, so a label has most room there
                // the two sides of a symmetric hill differ by rounding, so ignore a place only 0.1% flatter
                var slope = grid.Slope(column, row);
                if (slope < 0.999 * flattest) (flattest, labelAt) = (slope, found[0].From);
            }
        }

        return new ContourLine(level, pieces, labelAt);
    }

    private static ContourPiece[] CrossCell(double level, HeightGrid grid, int column, int row)
    {
        // the line at height 1 crosses each edge that has one end above 1 and one end below
        // the bottom edge climbs from 0 to 4, so it reaches 1 a quarter of the way along, and so does the left edge
        //
        //   4 ------- 8
        //   |         |
        //   *         |
        //   0 -*----- 4
        //
        // the cell is small, so a straight line between the two points is close to the true curve
        (double X, double Y, double Height)[] corners =
        [
            grid.Corner(column, row),
            grid.Corner(column + 1, row),
            grid.Corner(column + 1, row + 1),
            grid.Corner(column, row + 1),
        ];

        // the edges are in the order bottom, right, top and left
        var crossings = new List<(double X, double Y)>();
        for (var i = 0; i < 4; i++)
        {
            var (from, to) = (corners[i], corners[(i + 1) % 4]);
            if (IsHigh(from.Height) == IsHigh(to.Height)) continue;

            var t = (level - from.Height) / (to.Height - from.Height);
            crossings.Add((double.Lerp(from.X, to.X, t), double.Lerp(from.Y, to.Y, t)));
        }

        if (crossings.Count == 0) return [];
        if (crossings.Count == 2) return [new ContourPiece(crossings[0], crossings[1])];

        // a saddle: opposite corners match, so all four edges are crossed, and the points can be joined in two ways
        // the middle of the cell decides. Here its height is 5, the mean of the corners
        //
        //   9 -- * -- 1        9 -- * -- 1
        //   |      \  |        |  /      |
        //   *         *        *         *
        //   |  \      |        |      /  |
        //   1 -- * -- 9        1 -- * -- 9
        //
        //   at 4 the middle    at 6 the middle
        //   is high, so the    is low, so the
        //   9s are joined      1s are joined
        var (bottom, right, top, left) = (crossings[0], crossings[1], crossings[2], crossings[3]);
        var middleJoinsFirstCorner = IsHigh(grid.Middle(column, row)) == IsHigh(corners[0].Height);

        return middleJoinsFirstCorner
            ? [new ContourPiece(bottom, right), new ContourPiece(top, left)]
            : [new ContourPiece(left, bottom), new ContourPiece(right, top)];

        bool IsHigh(double height) => height >= level;
    }

    /// <summary>True in the outer tenth of the grid, where the frame could cut a label off.</summary>
    private static bool IsNearEdge(int cell) => cell is < HeightGrid.Cells / 10 or >= HeightGrid.Cells * 9 / 10;
}
