using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

public sealed partial class Plot
{
    /// <summary>
    /// Draws a vector field: the arrow that a function gives at each point, such as a gradient or a velocity, in ink
    /// unless it has a colour. The longest arrow just fits between its neighbours, and the others are in proportion.
    /// One that would be under a pixel long is not drawn, so a single very long arrow can hide the rest.
    /// </summary>
    /// <remarks>
    /// The function is sampled once now, in the middle of each cell of a grid of 17 by 13. Return NaN to leave an arrow
    /// out. One that would cover the label of a contour line is not drawn. A gradient needs EqualScales to look
    /// perpendicular to the contours.
    /// </remarks>
    public void VectorField(
        Func<double, double, (double X, double Y)> f,
        (double Min, double Max) x,
        (double Min, double Max) y,
        PlotColor? color = null)
    {
        ArgumentNullException.ThrowIfNull(f);

        AddArrows(f, x, y, color ?? PlotColor.Ink, equalLengths: false);
    }

    /// <summary>
    /// Draws a slope field (or direction field) of the differential equation $y' = f(x, y)$, as arrows of equal length
    /// that point the way $x$ increases, in ink unless it has a colour. A solution through the middle of an arrow runs
    /// along it.
    /// </summary>
    /// <remarks>Sampled in the same way as a vector field. A slope that is NaN or infinite has no arrow.</remarks>
    public void SlopeField(
        Func<double, double, double> f,
        (double Min, double Max) x,
        (double Min, double Max) y,
        PlotColor? color = null)
    {
        ArgumentNullException.ThrowIfNull(f);

        AddArrows(Step, x, y, color ?? PlotColor.Ink, equalLengths: true);

        (double X, double Y) Step(double atX, double atY)
        {
            // where the slope is infinite, a solution goes straight up or down
            // x increases in neither direction, so the arrow has no way to point
            var slope = f(atX, atY);
            if (double.IsInfinity(slope)) return (double.NaN, double.NaN);

            // a slope of 3 is 1 across and 3 up
            return (1, slope);
        }
    }

    private void AddArrows(
        Func<double, double, (double X, double Y)> f,
        (double Min, double Max) x,
        (double Min, double Max) y,
        PlotColor color,
        bool equalLengths)
    {
        RejectLog(LogX || LogY, "A field of arrows");
        CheckLimits(x, XScale, nameof(x));
        CheckLimits(y, YScale, nameof(y));

        var arrows = new List<FieldArrow>();
        for (var column = 0; column < ArrowField.Columns; column++)
        {
            for (var row = 0; row < ArrowField.Rows; row++)
            {
                // the middle of the first of 17 cells is half a cell in, at 0.5 / 17 of the way
                var middle = (
                    X: double.Lerp(x.Min, x.Max, (column + 0.5) / ArrowField.Columns),
                    Y: double.Lerp(y.Min, y.Max, (row + 0.5) / ArrowField.Rows));
                var step = f(middle.X, middle.Y);

                // a step is a length, so on an axis of dates it is a number of days and not a date
                if (!CanDraw(step.X, AxisScale.Linear))
                    throw OutOfRange(step.X, $"f{middle}", nameof(f), AxisScale.Linear);
                if (!CanDraw(step.Y, YScale)) throw OutOfRange(step.Y, $"f{middle}", nameof(f), YScale);

                if (!double.IsNaN(step.X) && !double.IsNaN(step.Y)) arrows.Add(new FieldArrow(middle, step));
            }
        }

        _marks.Add(
            new ArrowField(new AxisRange(x.Min, x.Max), new AxisRange(y.Min, y.Max), [.. arrows], color, equalLengths));
    }
}
