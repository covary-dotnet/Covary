using System.Text.RegularExpressions;
using System.Xml.Linq;
using Covary.Site.Shared;
using Covary.Site.Shared.Code;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Covary.Site.Docs.Library;

/// <summary>Reads the public types of the packages, and their XML comments, from the source.</summary>
public sealed class LibraryReader
{
    // what the build adds to each package, because of ImplicitUsings
    private const string ImplicitUsings = """
        global using System;
        global using System.Collections.Generic;
        global using System.IO;
        global using System.Linq;
        global using System.Net.Http;
        global using System.Threading;
        global using System.Threading.Tasks;
        """;

    // everything the site runs on, but not Covary itself, which comes from the source
    private static readonly MetadataReference[] References =
    [
        .. ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Where(path => !Path.GetFileName(path).StartsWith("Covary."))
            .Select(path => MetadataReference.CreateFromFile(path)),
    ];

    /// <summary>Such as Vector&lt;T&gt;.</summary>
    internal static readonly SymbolDisplayFormat NameFormat = new(
        genericsOptions: SymbolDisplayGenericsOptions.IncludeTypeParameters);

    private static readonly SymbolDisplayFormat TypeFormat =
        NameFormat.AddKindOptions(SymbolDisplayKindOptions.IncludeTypeKeyword);

    private static readonly SymbolDisplayFormat MemberFormat = FormatMembers(SymbolDisplayPropertyStyle.NameOnly);

    private static readonly SymbolDisplayFormat WritablePropertyFormat =
        FormatMembers(SymbolDisplayPropertyStyle.ShowReadWriteDescriptor);

    private readonly CSharpCompilation _compilation;

    // the page of each type, and the place of each member on it
    private readonly Dictionary<ISymbol, string> _addresses = new(SymbolEqualityComparer.Default);

    private readonly CommentReader _comments;

    private LibraryReader(CSharpCompilation compilation)
    {
        _compilation = compilation;
        _comments = new CommentReader(compilation, _addresses);
    }

    /// <summary>The packages, with the largest first.</summary>
    /// <param name="folder">Has a folder for each of them, such as Covary.Numerics.</param>
    public static IReadOnlyList<LibraryPackage> ReadPackages(string folder)
    {
        var files = Directory.EnumerateFiles(folder, "*.cs", SearchOption.AllDirectories)
            .Select(path => Path.GetRelativePath(folder, path).Replace('\\', '/'))
            .Where(name => name.Split('/')[1] is not ("bin" or "obj"))
            .Select(name => (name, File.ReadAllText(Path.Combine(folder, name))));

        return
        [
            .. Read(files)
                .GroupBy(type => type.Package)
                .OrderByDescending(types => types.Count())
                .Select(types => ReadPackage(Path.Combine(folder, types.Key), types.Key, [.. types])),
        ];
    }

    private static LibraryPackage ReadPackage(string folder, string name, IReadOnlyList<LibraryType> types)
    {
        var project = XDocument.Load(Path.Combine(folder, $"{name}.csproj"));
        var description = project.Descendants("Description").FirstOrDefault()
            ?? throw new InvalidOperationException($"{name}.csproj has no Description");

        var readme = File.ReadAllText(Path.Combine(folder, "README.md")).ReplaceLineEndings("\n");
        var program = Regex.Match(readme, "(?ms)(?<=^```csharp\n).*?(?=\n```$)");
        if (!program.Success) throw new InvalidOperationException($"The README of {name} has no ```csharp program");

        return new LibraryPackage(name, description.Value, program.Value, types);
    }

    /// <param name="files">Each with its package first, as in Covary.Plots/Plot.cs.</param>
    public static IReadOnlyList<LibraryType> Read(IEnumerable<(string Name, string Text)> files)
    {
        // Plot.cs goes before Plot.Axes.cs, so that the members of Plot start with those of its main file
        var sources = files
            .OrderBy(file => Path.ChangeExtension(file.Name, null), StringComparer.Ordinal)
            .Select(file => CSharpSyntaxTree.ParseText(file.Text, path: file.Name))
            .Append(CSharpSyntaxTree.ParseText(ImplicitUsings));

        var options = new CSharpCompilationOptions(
            OutputKind.DynamicallyLinkedLibrary,
            nullableContextOptions: NullableContextOptions.Enable);

        return new LibraryReader(CSharpCompilation.Create("Library", sources, References, options)).ReadTypes();
    }

    private LibraryType[] ReadTypes()
    {
        // a type that Roslyn cannot find would be on the page without its link and its colour
        var error = _compilation.GetDeclarationDiagnostics()
            .FirstOrDefault(problem => problem.Severity == DiagnosticSeverity.Error);
        if (error is not null) throw new InvalidOperationException($"The library does not compile: {error}");

        var types = FindTypes(_compilation.Assembly.GlobalNamespace)
            .Where(type => type.DeclaredAccessibility == Accessibility.Public)
            .OrderBy(type => type.Name, StringComparer.Ordinal)
            .ThenBy(type => type.Arity)
            .ToList();

        var unknown = types.FirstOrDefault(type => type.TypeKind == TypeKind.Delegate || type.GetTypeMembers()
            .Any(inner => inner is { IsExtension: false, DeclaredAccessibility: Accessibility.Public }));
        if (unknown is not null)
            throw new InvalidOperationException($"{unknown} is a delegate or has a type inside, which has no page yet");

        // a comment can link to any type, so every address comes before the first comment
        foreach (var type in types)
        {
            GiveAddresses(type);
        }

        return [.. types.Select(ReadType)];
    }

    private static IEnumerable<INamedTypeSymbol> FindTypes(INamespaceSymbol space) =>
        space.GetTypeMembers().Concat(space.GetNamespaceMembers().SelectMany(FindTypes));

    // ----- addresses -----

    private void GiveAddresses(INamedTypeSymbol type)
    {
        var path = type.ContainingNamespace.ToDisplayString().Replace("Covary.", "").Replace('.', '/');
        var address = $"/library/{Names.ToAddress($"{path}/{type.Name}")}";

        // HypothesisTestResult has the address without a number, so HypothesisTestResult<TDistribution> gets a 1
        var hasNamesake = type.Arity > 0 && type.ContainingNamespace.GetTypeMembers(type.Name, 0).Length > 0;
        _addresses[type] = hasNamesake ? $"{address}-{type.Arity}/" : $"{address}/";

        foreach (var overloads in FindMembers(type).GroupBy(member => member.Name))
        {
            foreach (var (index, member) in overloads.Index())
            {
                // .ctor, this[] and op_Addition start with a small letter, and the members that have a name do not
                var id = overloads.Key.Trim('.', '[', ']') + (index == 0 ? "" : $"-{index + 1}");
                _addresses[member] = $"{_addresses[type]}#{id}";

                // the compiler turns values.Mean() into SampleStatistics.Mean(values), and a comment refers to that one
                if (member is IMethodSymbol { AssociatedExtensionImplementation: { } called })
                    _addresses[called.OriginalDefinition] = _addresses[member];
            }
        }
    }

    // ----- types and members -----

    private LibraryType ReadType(INamedTypeSymbol type)
    {
        var file = type.Locations[0].SourceTree!.FilePath;
        var package = file.Split('/')[0];

        return new LibraryType(
            type.ToDisplayString(NameFormat),
            package,
            type.ContainingNamespace.ToDisplayString()[package.Length..].TrimStart('.'),
            file,
            _addresses[type],
            WriteDeclaration(type),
            _comments.Read(type, type),
            ReadGroups(type));
    }

    private static IEnumerable<ISymbol> FindMembers(INamedTypeSymbol type) => type.GetMembers()
        .SelectMany(member => member is INamedTypeSymbol { IsExtension: true } block ? block.GetMembers() : [member])
        .Where(IsShown)
        .OrderByDescending(member => member is IMethodSymbol { MethodKind: MethodKind.Constructor });

    /// <summary>
    /// Leaves out what the compiler adds, such as the Equals of a record, but not the constructor in new Plot(). It
    /// also leaves out what editors hide, such as a method that only the compiler calls.
    /// </summary>
    private static bool IsShown(ISymbol member)
    {
        var isAccessor = member is IMethodSymbol { AssociatedSymbol: not null };
        var isDefaultConstructor = member is IMethodSymbol { MethodKind: MethodKind.Constructor, Parameters: [] }
            && member.ContainingType.TypeKind == TypeKind.Class;

        return member.DeclaredAccessibility == Accessibility.Public
            && !isAccessor
            && (!member.IsImplicitlyDeclared || isDefaultConstructor)
            && member.GetAttributes().All(attribute => attribute.AttributeClass?.Name != "EditorBrowsableAttribute");
    }

    private IReadOnlyList<MemberGroup> ReadGroups(INamedTypeSymbol type) =>
    [
        .. FindMembers(type)
            .GroupBy(member => member.ContainingType, SymbolEqualityComparer.Default)
            .Select(members => new MemberGroup(
                WriteReceiver((INamedTypeSymbol)members.Key!),
                [.. members.Select(member => ReadMember(member, type))])),
    ];

    private LibraryMember ReadMember(ISymbol member, INamedTypeSymbol type)
    {
        var signature = WriteSignature(member);
        var withoutType = FormatOf(member).RemoveMemberOptions(SymbolDisplayMemberOptions.IncludeType);

        return new LibraryMember(
            _addresses[member].Split('#')[1],
            signature,
            NameAt: signature.Count - member.ToDisplayParts(withoutType).Length,
            _comments.Read(member, type));
    }

    // ----- code -----

    /// <summary>class LinearMean : IMeanFunction. Roslyn writes this without the part after the colon.</summary>
    private IReadOnlyList<CodePart> WriteDeclaration(INamedTypeSymbol type)
    {
        var hasOwnBase = type is { TypeKind: TypeKind.Class, BaseType.SpecialType: SpecialType.None };

        // the compiler adds IEquatable to every record
        var parents = type.Interfaces
            .Where(parent => parent.Name != nameof(IEquatable<>))
            .Prepend(hasOwnBase ? type.BaseType : null)
            .OfType<INamedTypeSymbol>()
            .SelectMany((parent, index) => Write(parent.ToDisplayParts(NameFormat))
                .Prepend(new CodePart(index == 0 ? " : " : ", ", "")));

        var isAbstract = type is { IsAbstract: true, TypeKind: TypeKind.Class };
        return
        [
            .. WriteKeyword("static", when: type.IsStatic),
            .. WriteKeyword("abstract", when: isAbstract),
            .. Write(type.ToDisplayParts(TypeFormat), type),
            .. parents,
            .. WriteConstraints(type),
        ];
    }

    /// <summary>ReadOnlySpan&lt;T&gt; values where T : INumber&lt;T&gt;, for a block of extension members.</summary>
    private IReadOnlyList<CodePart>? WriteReceiver(INamedTypeSymbol type) => type.ExtensionParameter is { } receiver
        ? [.. Write(receiver.ToDisplayParts(MemberFormat)), .. WriteConstraints(type)]
        : null;

    private IEnumerable<CodePart> WriteConstraints(INamedTypeSymbol type)
    {
        var withConstraints = NameFormat.AddGenericsOptions(SymbolDisplayGenericsOptions.IncludeTypeConstraints);

        return Write(type.ToDisplayParts(withConstraints).Skip(type.ToDisplayParts(NameFormat).Length));
    }

    private IReadOnlyList<CodePart> WriteSignature(ISymbol member)
    {
        // every operator and enum value is static, and so is every member of a static class
        var isOperator = member
            is IMethodSymbol { MethodKind: MethodKind.UserDefinedOperator or MethodKind.Conversion };
        var saysStatic = member.IsStatic
            && !isOperator
            && member.ContainingType is { IsStatic: false, TypeKind: not TypeKind.Enum };

        var isInClass = member.ContainingType.TypeKind == TypeKind.Class;

        return
        [
            .. WriteKeyword("static", when: saysStatic),
            .. WriteKeyword("abstract", when: isInClass && member.IsAbstract),
            .. WriteKeyword("virtual", when: isInClass && member.IsVirtual),
            .. Write(member.ToDisplayParts(FormatOf(member)), member),
        ];
    }

    private static SymbolDisplayFormat FormatOf(ISymbol member) =>
        member is IPropertySymbol { SetMethod.DeclaredAccessibility: Accessibility.Public }
            ? WritablePropertyFormat
            : MemberFormat;

    private static CodePart[] WriteKeyword(string word, bool when) =>
        when ? [new CodePart(word, "text-keyword"), new CodePart(" ", "")] : [];

    /// <param name="own">What the code declares. Its name stands out, and does not link to itself.</param>
    private IEnumerable<CodePart> Write(IEnumerable<SymbolDisplayPart> parts, ISymbol? own = null)
    {
        foreach (var part in parts)
        {
            var symbol = part.Symbol?.OriginalDefinition;

            if (own is not null && SymbolEqualityComparer.Default.Equals(symbol, own))
                yield return new CodePart(part.ToString(), "font-semibold");
            else if (symbol is IFieldSymbol { ContainingType: { TypeKind: TypeKind.Enum } type })
                yield return new CodePart($"{type.Name}.{symbol.Name}", "");
            else
                yield return new CodePart(
                    part.ToString(),
                    CSharpColors.ColorOf(part),
                    symbol is INamedTypeSymbol ? _addresses.GetValueOrDefault(symbol) : null);
        }
    }

    private static SymbolDisplayFormat FormatMembers(SymbolDisplayPropertyStyle propertyStyle) => new(
        propertyStyle: propertyStyle,
        genericsOptions: SymbolDisplayGenericsOptions.IncludeTypeParameters
            | SymbolDisplayGenericsOptions.IncludeTypeConstraints,
        memberOptions: SymbolDisplayMemberOptions.IncludeType | SymbolDisplayMemberOptions.IncludeParameters,
        parameterOptions: SymbolDisplayParameterOptions.IncludeType
            | SymbolDisplayParameterOptions.IncludeName
            | SymbolDisplayParameterOptions.IncludeParamsRefOut
            | SymbolDisplayParameterOptions.IncludeDefaultValue,
        miscellaneousOptions: SymbolDisplayMiscellaneousOptions.UseSpecialTypes
            | SymbolDisplayMiscellaneousOptions.IncludeNullableReferenceTypeModifier);
}
