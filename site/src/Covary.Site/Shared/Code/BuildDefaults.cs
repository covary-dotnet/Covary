using Microsoft.CodeAnalysis;

namespace Covary.Site.Shared.Code;

/// <summary>What a build gives to a project, for C# that is compiled while this program runs.</summary>
internal static class BuildDefaults
{
    /// <summary>What ImplicitUsings adds.</summary>
    public const string Usings = """
        global using System;
        global using System.Collections.Generic;
        global using System.IO;
        global using System.Linq;
        global using System.Net.Http;
        global using System.Threading;
        global using System.Threading.Tasks;
        """;

    /// <summary>Everything that this program runs on, and Covary too.</summary>
    public static readonly PortableExecutableReference[] References =
    [
        .. ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Select(path => MetadataReference.CreateFromFile(path)),
    ];
}
