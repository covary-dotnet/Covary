using System.Text.RegularExpressions;

namespace Covary.Site.Shared;

/// <summary>Turns a name from the code, such as LinearAlgebra, into something to read or an address.</summary>
internal static class Names
{
    /// <summary>Linear and Algebra. For IMeanFunction, the words are I, Mean and Function.</summary>
    public static string[] SplitWords(string name) =>
        Regex.Split(name, "(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])");

    /// <summary>linear-algebra. A path keeps its slashes.</summary>
    public static string ToAddress(string name) => string.Join('-', SplitWords(name)).ToLowerInvariant();

    /// <summary>Linear algebra. Text has British spelling, so Optimization is Optimisation.</summary>
    public static string ToTitle(string name)
    {
        var words = string.Join(' ', SplitWords(name)).ToLowerInvariant().Replace("ization", "isation");

        return char.ToUpperInvariant(words[0]) + words[1..];
    }
}
