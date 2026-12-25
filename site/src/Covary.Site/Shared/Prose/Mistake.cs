namespace Covary.Site.Shared.Prose;

/// <summary>Something in the content folder that stops the build. The line is counted from 1.</summary>
public sealed record Mistake(string File, int Line, string Message)
{
    public override string ToString() => $"content/{File}({Line}): {Message}";
}
