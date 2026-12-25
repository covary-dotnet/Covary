using Covary.Site.Shared.Code;

namespace Covary.Site.Docs.Library;

/// <summary>A public type of a package, as its page shows it.</summary>
/// <param name="Name">With its type parameters, such as Vector&lt;T&gt;.</param>
/// <param name="Package">Such as Covary.Numerics.</param>
/// <param name="Area">The namespace inside the package, such as LinearAlgebra, or "".</param>
/// <param name="File">Its source, such as Covary.Numerics/LinearAlgebra/Vector.cs.</param>
/// <param name="Address">Its page, such as /library/numerics/linear-algebra/vector/.</param>
/// <param name="Declaration">Such as class Vector&lt;T&gt; where T : INumberBase&lt;T&gt;.</param>
/// <param name="Groups">The public members, in the order of the source.</param>
public sealed record LibraryType(
    string Name,
    string Package,
    string Area,
    string File,
    string Address,
    IReadOnlyList<CodePart> Declaration,
    LibraryComment Comment,
    IReadOnlyList<MemberGroup> Groups)
{
    /// <summary>Such as Vector, without its type parameters.</summary>
    public string PlainName => Name.Split('<')[0];

    public string Namespace => Area == "" ? Package : $"{Package}.{Area}";
}

/// <param name="Receiver">
/// What the members are called on, if they are extensions: ReadOnlySpan&lt;T&gt; values for values.Mean().
/// </param>
public sealed record MemberGroup(IReadOnlyList<CodePart>? Receiver, IReadOnlyList<LibraryMember> Members);

/// <param name="Id">Its name on the page, for a link.</param>
/// <param name="NameAt">Where its name starts in the signature, after a word such as static and the type.</param>
public sealed record LibraryMember(
    string Id,
    IReadOnlyList<CodePart> Signature,
    int NameAt,
    LibraryComment Comment)
{
    /// <summary>Whether it is a value that a type has, or a value of an enum, and not something to call.</summary>
    public bool IsProperty => Signature.All(part => part.Text != "(");
}

/// <summary>What an XML comment says, as HTML. A part that is not there is "".</summary>
/// <param name="Description">The summary as plain text.</param>
public sealed record LibraryComment(
    string Summary,
    string Description,
    string Remarks,
    string Example,
    string Returns,
    IReadOnlyList<(string Name, string Text)> Parameters,
    IReadOnlyList<(string Type, string Text)> Exceptions);
