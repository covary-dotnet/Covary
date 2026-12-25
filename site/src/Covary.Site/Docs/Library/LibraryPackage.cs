using Covary.Site.Shared;

namespace Covary.Site.Docs.Library;

/// <summary>A package of the library, as its page shows it.</summary>
/// <param name="Description">What the project file says about it.</param>
/// <param name="Example">The first program in its README, which CI runs. The results are in its comments.</param>
public sealed record LibraryPackage(
    string Name,
    string Description,
    string Example,
    IReadOnlyList<LibraryType> Types)
{
    /// <summary>Such as Gaussian processes.</summary>
    public string Title => Names.ToTitle(ShortName);

    /// <summary>Such as gaussian-processes, for an address and for its part of the Library page.</summary>
    public string Id => Names.ToAddress(ShortName);

    /// <summary>Such as /library/gaussian-processes/.</summary>
    public string Address => $"{Addresses.Library}{Id}/";

    /// <summary>By name. The types in no area come first.</summary>
    public IEnumerable<LibraryArea> Areas => Types
        .GroupBy(type => type.Area)
        .OrderBy(types => types.Key)
        .Select(types => new LibraryArea(this, types.Key, [.. types]));

    /// <summary>The types in no area, and there may be none.</summary>
    public LibraryArea Root => Areas.FirstOrDefault(area => area.Name == "") ?? new(this, "", []);

    private string ShortName => Name.Replace("Covary.", "");
}

/// <summary>A namespace inside a package, or the types that are in none.</summary>
/// <param name="Name">Such as LinearAlgebra, or "".</param>
public sealed record LibraryArea(LibraryPackage Package, string Name, IReadOnlyList<LibraryType> Types)
{
    public string Title => Name == "" ? "Types" : Names.ToTitle(Name);

    /// <summary>Such as Covary.Numerics.LinearAlgebra.</summary>
    public string Namespace => Name == "" ? Package.Name : $"{Package.Name}.{Name}";

    /// <summary>Such as linear-algebra.</summary>
    public string Id => Names.ToAddress(Name);

    /// <summary>Such as /library/numerics/linear-algebra/. Without a name, it is the page of the package.</summary>
    public string Address => Name == "" ? Package.Address : $"{Package.Address}{Id}/";
}
