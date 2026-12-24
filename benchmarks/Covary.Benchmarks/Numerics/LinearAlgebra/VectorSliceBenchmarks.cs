using System.Numerics.Tensors;
using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>What the copy made by vector[range] costs, beside a view of the same numbers.</summary>
[MemoryDiagnoser]
public class VectorSliceBenchmarks
{
    private Vector<double> _vector = null!;
    private Range _range;

    [Params(4, 256, 16384)]
    public int Length { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var values = new double[Length * 2];
        for (var i = 0; i < values.Length; i++)
            values[i] = Math.Sin(i);

        _vector = Vector<double>.From(values);
        _range = (Length / 2)..(Length / 2 + Length);
    }

    [Benchmark(Baseline = true)]
    public double VectorCopy()
    {
        var slice = _vector[_range];
        return slice.Dot(slice);
    }

    [Benchmark]
    public double SpanView()
    {
        var slice = _vector.AsSpan()[_range];
        return TensorPrimitives.Dot<double>(slice, slice);
    }
}
