namespace Covary.Site.Shared.Code;

/// <summary>A piece of C# or F#, such as one word.</summary>
/// <param name="Color">The class for its look, or "".</param>
/// <param name="Address">The page that it links to, if there is one.</param>
public sealed record CodePart(string Text, string Color, string? Address = null);
