using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Plots;

// at which angle does a ball fly furthest, if the air slows it down? Without air it is 45 degrees
// take a baseball at about 100 miles an hour, with rounded numbers in metres, kilograms and seconds. Its size and
// its drag coefficient at that speed are from www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-on-a-baseball
const double Speed = 45, Mass = 0.145, Radius = 0.037, DragCoefficient = 0.3;
const double Gravity = 9.81, AirDensity = 1.225; // at sea level and 15 degrees Celsius

// the air pushes back with a force of density * coefficient * area * speed^2 / 2. Acceleration is force / mass, so
// this times speed^2 is the acceleration. It leaves out wind and spin, and the coefficient really changes with speed
const double Drag = AirDensity * DragCoefficient * Math.PI * Radius * Radius / 2 / Mass;

// y holds the position and then the velocity: distance, height, and how fast each of them changes
Trajectory<Vector<double>> Throw(double angle, double drag)
{
    var (sin, cos) = Math.SinCos(angle * Math.PI / 180);
    Vector<double> initial = [0, 0, Speed * cos, Speed * sin];
    Vector<double> gravity = [0, -Gravity];

    // a differential equation says how fast y changes: the position by the velocity, and the velocity by the
    // acceleration. velocity.Norm is the speed, so velocity.Norm * velocity has a length of speed^2, as the drag needs
    // the minus is there because the drag points against the velocity
    Vector<double> Slope(double t, Vector<double> y)
    {
        var velocity = y[2..];
        var acceleration = gravity - drag * velocity.Norm * velocity;

        return Vector<double>.Concat(velocity, acceleration);
    }

    // when it lands is not known, so stop once the height is below 0. No throw stays up longer than one straight up
    // without air, which takes 2 * speed / gravity = 9.2 seconds, so 10 is enough
    return DifferentialEquation.SolveAdaptively(Slope, initial, (0, 10), tolerance: 1e-8, until: (t, y) => y[1] < 0);
}

double Distance(double angle, double drag) => Throw(angle, drag).Values[^1][0];

// without air there is a formula, speed^2 / gravity at 45 degrees, so check the program with that first
Console.WriteLine($"Without air, 45 degrees: {Distance(45, drag: 0):F2} m. Formula: {Speed * Speed / Gravity:F2} m");

// with air there is none, so search. The lowest point of minus the distance is the longest throw
var best = Minimum.Between(angle => -Distance(angle, Drag), 0, 90).Position;
Console.WriteLine($"With air, 45 degrees: {Distance(45, Drag):F1} m");
Console.WriteLine($"With air, best angle: {best:F1} degrees, {Distance(best, Drag):F1} m");

var plot = new Plot { Title = "A ball thrown at 45 m/s", XLabel = "Distance (m)", YLabel = "Height (m)" };
plot.EqualScales = true; // so that 45 degrees looks like 45 degrees
void Draw(Trajectory<Vector<double>> path, string label, PlotColor color) =>
    plot.Line([.. path.Values.Select(y => y[0])], [.. path.Values.Select(y => y[1])], label, color);
Draw(Throw(45, drag: 0), "45 degrees, without air", PlotColor.Green);
Draw(Throw(45, Drag), "45 degrees, with air", PlotColor.Rust);
Draw(Throw(best, Drag), $"{best:F1} degrees, the best with air", PlotColor.Blue);
plot.Save("throw.svg");
