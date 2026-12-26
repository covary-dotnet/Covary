using Covary.GaussianProcesses.Kernels.Composition;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// A covariance function $k(x, x')$, which says how strongly the function values at two points vary together. A kernel
/// of your own must be symmetric, $k(x, x') = k(x', x)$, or Fit and Train throw.
/// </summary>
/// <remarks>
/// A point is a list with one value for each input, such as an hour and a height. A kernel of your own reads
/// <c>x1[0]</c> and <c>x2[0]</c>. If it reads more than one input, it must also override InputCount.
/// </remarks>
public abstract class Kernel
{
    /// <summary>The covariance of the sum of two independent functions, one from each kernel.</summary>
    public static Kernel operator +(Kernel left, Kernel right) => new SumKernel(left, right);

    /// <summary>
    /// Multiplies the covariances, so function values vary together only where both kernels say so. Only the product of
    /// the two variances matters, and training cannot tell them apart.
    /// </summary>
    public static Kernel operator *(Kernel left, Kernel right) => new ProductKernel(left, right);

    /// <summary>
    /// Applies this kernel to one of several inputs, counted from 0, and ignores the others. If input 0 is the hour and
    /// input 1 the height, <c>new Periodic(1, 24, 1).On(0)</c> is a daily cycle that is the same at every height.
    /// </summary>
    public Kernel On(int input)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(input);

        return new KernelOnInputs(this, input..(input + 1));
    }

    /// <summary>
    /// Applies this kernel to some of the inputs: <c>1..3</c> is inputs 1 and 2, and <c>1..</c> is all but the first.
    /// </summary>
    public Kernel On(Range inputs) => new KernelOnInputs(this, inputs);

    /// <summary>
    /// How many inputs the kernel reads, or null if it can read any number. Points with another number are an error, so
    /// that none is ignored in silence.
    /// </summary>
    public virtual int? InputCount => 1;

    /// <summary>
    /// Calculates the covariance between two points as measured by the kernel. For a point and itself, that is the
    /// prior variance of the curve there, and its square root is the prior standard deviation.
    /// </summary>
    public abstract double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2);

    /// <summary>The covariance between two points with one input.</summary>
    public double Covariance(double x1, double x2) => Covariance([x1], [x2]);

    /// <summary>How many settings the kernel has, also how many derivatives Gradient returns.</summary>
    public abstract int SettingCount { get; }

    /// <summary>
    /// The numbers that training moves, usually logs. The kernels here give the log of each setting (hyperparameter),
    /// in constructor order, so that any step keeps every setting above 0. Composed kernels list the left ones first.
    /// </summary>
    public abstract Vector<double> LogSettings { get; }

    /// <summary>
    /// Makes the same kind of kernel with different settings. Throw an ArgumentOutOfRangeException for settings that
    /// the kernel cannot have, so that training can try a shorter step.
    /// </summary>
    public abstract Kernel WithLogSettings(ReadOnlySpan<double> logSettings);

    /// <summary>Returns the derivatives that WriteGradient writes, as a new vector.</summary>
    public Vector<double> Gradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        var gradient = new Vector<double>(SettingCount);
        WriteGradient(x1, x2, gradient.AsWritableSpan());

        return gradient;
    }

    /// <summary>The same derivatives for two points with one input.</summary>
    public Vector<double> Gradient(double x1, double x2) => Gradient([x1], [x2]);

    /// <summary>
    /// Writes the derivative of the covariance with respect to each of the LogSettings, in their order. The destination
    /// must hold exactly SettingCount values. An override must write every one, as the same buffer is reused between
    /// calls.
    /// </summary>
    public abstract void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination);

    /// <summary>True for the kernels of the library. Fit checks any other by swapping the points.</summary>
    internal virtual bool IsKnownSymmetric => false;

    /// <summary>
    /// For points with this many inputs, the one that the kernel reads and its curves as a state that moves along it.
    /// Null if they have no such state, or the kernel reads several inputs.
    /// </summary>
    internal virtual (int Input, StateSpace Curve)? StateSpace(int inputs) => null;

    /// <summary>Checks that the kernel reads points with this many inputs. A composed one asks its parts.</summary>
    internal virtual void CheckInputCount(int count)
    {
        if (InputCount is { } expected && count != expected) throw WrongInputCount(count);
    }

    private protected void CheckInputCount(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        if (x1.Length != InputCount || x2.Length != InputCount)
            throw WrongInputCount(x1.Length != InputCount ? x1.Length : x2.Length);
    }

    /// <summary>What to do if the points have another number of inputs than the kernel reads.</summary>
    private protected virtual string WhatToDo =>
        "Choose one with On, as in On(0). A kernel of your own that reads more says so in InputCount";

    private ArgumentException WrongInputCount(int count) => new(
        $"The number of inputs for {GetType().Name} is {InputCount}, but the points have {count}. {WhatToDo}");

    /// <summary>Returns the setting, so a kernel can check it while storing it.</summary>
    internal static double CheckSetting(double setting, string name)
    {
        // a length scale of 0 divides by 0, and training needs the log of each setting
        if (!double.IsFinite(setting) || setting <= 0)
            throw new ArgumentOutOfRangeException(name, setting, $"{name} must be finite and above 0");

        return setting;
    }

    private protected void CheckSettingCount(ReadOnlySpan<double> logSettings)
    {
        if (logSettings.Length != SettingCount)
            throw WrongSettingCount(logSettings.Length, nameof(logSettings));
    }

    private protected void CheckLength(Span<double> destination)
    {
        if (destination.Length != SettingCount)
            throw WrongSettingCount(destination.Length, nameof(destination));
    }

    private ArgumentException WrongSettingCount(int count, string name) =>
        new($"Expected {SettingCount} values, one for each kernel setting, but got {count}", name);
}
