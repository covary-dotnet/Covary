namespace Covary.Numerics;

/// <summary>
/// The arguments were fine, but there is no answer, or none that can be found. A singular matrix has no inverse, and
/// the area under $1/x$ from 0 to 1 is infinite.
/// </summary>
/// <remarks>A mistake in an argument, such as a NaN or the wrong length, is an ArgumentException instead.</remarks>
/// <param name="message">What went wrong, and what to do about it.</param>
/// <param name="innerException">The exception that caused it, or null.</param>
public sealed class CalculationException(string message, Exception? innerException = null)
    : ArithmeticException(message, innerException);
