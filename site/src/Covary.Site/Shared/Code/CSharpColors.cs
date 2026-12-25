using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Covary.Site.Shared.Code;

/// <summary>Colours C#: the code of a lesson, and the signatures of the library.</summary>
internal static class CSharpColors
{
    public static IEnumerable<CodePart> Split(string code) => SyntaxFactory
        .ParseCompilationUnit(code)
        .DescendantTokens()
        .SelectMany(token => token.LeadingTrivia.Select(SplitSpace)
            .Append(new CodePart(token.Text, ColorOf(token)))
            .Concat(token.TrailingTrivia.Select(SplitSpace)));

    /// <summary>Roslyn keeps comments with the spaces and line ends between two tokens.</summary>
    private static CodePart SplitSpace(SyntaxTrivia space)
    {
        var isComment = space.Kind() is SyntaxKind.SingleLineCommentTrivia or SyntaxKind.MultiLineCommentTrivia;
        return new CodePart(space.ToFullString(), isComment ? "text-quiet" : "");
    }

    /// <summary>The colour of one word of a signature, where Roslyn knows what is a type.</summary>
    public static string ColorOf(SymbolDisplayPart word) => word.Kind switch
    {
        SymbolDisplayPartKind.Keyword => "text-keyword",
        SymbolDisplayPartKind.NumericLiteral or SymbolDisplayPartKind.StringLiteral => "text-literal",
        _ when word.Symbol is INamedTypeSymbol => "text-type",
        _ => "",
    };

    private static string ColorOf(SyntaxToken token) => token.Kind() switch
    {
        SyntaxKind.IdentifierToken when token.Parent is IdentifierNameSyntax { IsVar: true } => "text-keyword",
        SyntaxKind.IdentifierToken when token.Parent is SimpleNameSyntax name && IsType(name) => "text-type",
        var kind when SyntaxFacts.IsKeywordKind(kind) => "text-keyword",
        _ when IsLiteral(token) => "text-literal",
        _ => "",
    };

    /// <summary>A number or a string, and in $"{x:F2}" the parts outside x.</summary>
    private static bool IsLiteral(SyntaxToken token) => token.Parent
        is LiteralExpressionSyntax
        or InterpolatedStringExpressionSyntax
        or InterpolatedStringTextSyntax
        or InterpolationFormatClauseSyntax;

    /// <summary>
    /// The syntax shows most types, as in new Plot(). It cannot tell the type in Math.Sqrt from the variable in
    /// plot.Bars, but a variable starts with a small letter.
    /// </summary>
    private static bool IsType(SimpleNameSyntax name)
    {
        var isBeforeDot = name.Parent is MemberAccessExpressionSyntax access && access.Expression == name;

        return SyntaxFacts.IsInTypeOnlyContext(name) || (isBeforeDot && char.IsUpper(name.Identifier.Text[0]));
    }
}
