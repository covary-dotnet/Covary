using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;
using Covary.Plots;

// the height of the tide each hour, in metres from its average. The gauge was off from 12:00 to 16:00
double[] hours = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23];
double[] heights =
[
    0.08, 0.84, 1.27, 1.54, 1.40, 0.83, 0.23, -0.75, -1.22, -1.56, -1.46, -0.94,
    1.08, 0.60, -0.29, -1.19, -1.41, -1.53, -1.19
];

// start from a guess at how quickly the tide turns and how noisy the gauge is, and let training improve it
var guess = new GaussianProcess(new Rbf(lengthScale: 2, variance: 1), noiseVariance: 0.01);
var trainer = new GaussianProcessTrainer(new Bfgs<double>(tolerance: 1e-5, maxIterations: 100));
var tide = trainer.Train(hours, heights, guess).Posterior;

// 95% of a normal distribution lies within 1.96 standard deviations of its mean
double Margin(double hour) => 1.96 * tide.Predict(hour).StandardDeviation;
Console.WriteLine($"Height at 14:00: {tide.Predict(14).Mean:F2} m, give or take {Margin(14):F2} m");

double[] times = [.. Enumerable.Range(0, 231).Select(i => i / 10.0)];
double[] lower = [.. times.Select(t => tide.Predict(t).Mean - Margin(t))];
double[] upper = [.. times.Select(t => tide.Predict(t).Mean + Margin(t))];

var plot = new Plot { Title = "Height of the tide", XLabel = "Hour", YLabel = "Metres" };
plot.FillBetween(times, lower, upper, label: "95% interval at each point", color: PlotColor.Blue);
plot.Function(t => tide.Predict(t).Mean, 0, 23, label: "Fitted curve", color: PlotColor.Blue);
plot.Scatter(hours, heights, label: "Readings", color: PlotColor.Rust);
plot.Save("tide.svg");
