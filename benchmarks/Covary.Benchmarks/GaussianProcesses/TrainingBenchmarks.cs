using BenchmarkDotNet.Attributes;
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;

namespace Covary.Benchmarks.GaussianProcesses;

/// <summary>
/// Training a Gaussian process with one kernel or three, on 16 to 512 readings, for 1 step and for 20.
/// </summary>
[MemoryDiagnoser]
public class TrainingBenchmarks
{
    private readonly GaussianProcess _oneKernel = new(new Rbf(1.1, 2), 0.2);
    private readonly GaussianProcess _sumAndProduct =
        new(new Rbf(1.1, 2) + new Matern32(0.8, 1.3) * new Matern52(2.1, 0.7), 0.2);
    private GaussianProcessTrainer _trainer = null!;
    private double[] _x = null!;
    private double[] _y = null!;

    [Params(16, 64, 128, 256, 512)]
    public int Observations { get; set; }

    [Params(1, 20)]
    public int Steps { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        _trainer = new GaussianProcessTrainer(new GradientDescent<double>(0.001, 1e-8, Steps));
        _x = new double[Observations];
        _y = new double[Observations];
        for (var i = 0; i < Observations; i++)
        {
            _x[i] = 10.0 * i / (Observations - 1);
            _y[i] = Math.Sin(_x[i]) + 0.1 * Math.Cos(7 * _x[i]);
        }

        if (OneKernel().Optimization.Iterations != Steps || SumAndProduct().Optimization.Iterations != Steps)
            throw new InvalidOperationException($"Expected {Steps} training steps");
    }

    [Benchmark]
    public TrainingResult OneKernel() => _trainer.Train(_x, _y, _oneKernel);

    [Benchmark]
    public TrainingResult SumAndProduct() => _trainer.Train(_x, _y, _sumAndProduct);
}
