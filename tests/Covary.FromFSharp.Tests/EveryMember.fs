/// Reports what is public and has no F# test yet, so that nobody has to remember these tests.
module Covary.FromFSharp.Tests.EveryMember

open System
open System.ComponentModel
open System.IO
open System.Reflection
open System.Reflection.Metadata
open System.Reflection.Metadata.Ecma335
open System.Reflection.PortableExecutable
open System.Runtime.CompilerServices
open Xunit

/// What F# does not have to call, written as in the report below, and the reason. Empty is best.
let exceptions: (string * string) list = []

let tests = Assembly.GetExecutingAssembly()

// every package in src has its dll beside the tests, and so will a new one
let packages =
    Directory.GetFiles(AppContext.BaseDirectory, "Covary.*.dll")
    |> Array.map (Path.GetFileNameWithoutExtension >> Assembly.Load)
    |> Array.except [ tests ]

/// The members and the types of other assemblies that these tests use. The compiler writes both in tables in the dll,
/// with the overload that it chose, so there is no list of names here that could go out of date.
let usedMembers, usedTypes =
    use file = new PEReader(File.OpenRead tests.Location)
    let tables = file.GetMetadataReader()

    // the number of the table, and then that of the row
    let tokens (table: TableIndex) = [ for row in 1 .. tables.GetTableRowCount table -> (int table <<< 24) + row ]

    // inside a generic function a token can stand for Vector<'T>. To look it up, .NET wants a type for every 'T, and
    // float suits all of Covary. Where it does not suit, the member is one of the tests' own, and is left out
    let floats = Array.create 9 typeof<float>
    let resolve (token: int) =
        try
            [ tests.ManifestModule.ResolveMember(token, floats, floats) ]
        with :? TypeLoadException ->
            []

    List.collect resolve (tokens TableIndex.MemberRef),
    List.map tests.ManifestModule.ResolveType (tokens TableIndex.TypeRef)

/// The constructors, methods, operators and indexers of a type. With these F# has to choose an overload, and to turn
/// its own functions, tuples and arrays into those of .NET. The rest is as in C#, or is written in another way.
let membersOf (publicType: Type) =
    let isWrittenByTheCompiler (m: MethodBase) = m.IsDefined typeof<CompilerGeneratedAttribute>

    // such as what foreach and [1, 2] of C# call
    let isHiddenFromEditors (m: MethodBase) =
        match m.GetCustomAttribute<EditorBrowsableAttribute>() with
        | null -> false
        | attribute -> attribute.State = EditorBrowsableState.Never

    // = of F# calls Equals, for every type
    let isEquality (m: MethodBase) = List.contains m.Name [ "Equals"; "op_Equality"; "op_Inequality" ]

    // .NET gives them to every delegate, and nobody calls them
    let isOldAsync (m: MethodBase) =
        m.DeclaringType.IsSubclassOf typeof<Delegate> && List.contains m.Name [ "BeginInvoke"; "EndInvoke" ]

    // an indexer has parameters, and an extension property is a static method that is not special, so both count
    let isPlainProperty (m: MethodBase) =
        m.IsSpecialName
        && (m.Name.StartsWith "get_" && m.GetParameters().Length = 0
            || m.Name.StartsWith "set_" && m.GetParameters().Length = 1)

    // the same arguments as in the base class or the interface, where it counts
    let fromInterfaces =
        if publicType.IsInterface then
            []
        else
            [ for face in publicType.GetInterfaces() do
                  if Array.contains face.Assembly packages then
                      yield! (publicType.GetInterfaceMap face).TargetMethods ]
    let isInherited (m: MethodInfo) =
        m.GetBaseDefinition().DeclaringType <> publicType || List.exists m.HasSameMetadataDefinitionAs fromInterfaces

    let declared =
        BindingFlags.Public ||| BindingFlags.Instance ||| BindingFlags.Static ||| BindingFlags.DeclaredOnly
    let constructors = [ for constructor in publicType.GetConstructors() -> constructor :> MethodBase ]
    let methods = [ for m in publicType.GetMethods declared do if not (isInherited m) then m :> MethodBase ]
    let leftOut = [ isWrittenByTheCompiler; isHiddenFromEditors; isEquality; isOldAsync; isPlainProperty ]
    constructors @ methods |> List.filter (fun m -> not (leftOut |> List.exists (fun rule -> rule m)))

// the compiler nests types of its own, with a < in the name, in a class with extensions
let publicTypes =
    packages |> Array.collect _.GetExportedTypes() |> Array.filter (fun t -> not (t.FullName.Contains '<'))

let rec nameOf (t: Type) =
    if t.IsGenericType then
        let arguments = t.GetGenericArguments() |> Seq.map nameOf |> String.concat ", "
        $"{t.Name.Split('`')[0]}<{arguments}>"
    else
        t.Name

let describe (m: MethodBase) =
    let parameters = m.GetParameters() |> Seq.map (fun p -> $"{nameOf p.ParameterType} {p.Name}") |> String.concat ", "
    let name = if m.IsConstructor then "new" else m.Name
    $"{m.DeclaringType.Namespace}.{nameOf m.DeclaringType}.{name}({parameters})"

/// The tests of Covary.Numerics.Algebra are in Numerics/Algebra.fs, and those of Covary.Plots in Plots.fs.
let fileFor (publicType: Type) =
    match publicType.Namespace.Split '.' with
    | [| _; "Numerics"; subject |] -> $"Numerics/{subject}.fs"
    | parts -> $"{parts[1]}.fs"

/// What a report says of a member, or of an enum or a type with nothing but properties, and whether F# uses it.
let namesOf (publicType: Type) =
    match membersOf publicType with
    | [] -> [ $"{publicType.Namespace}.{nameOf publicType}", List.contains publicType usedTypes ]
    | members -> [ for m in members -> describe m, List.exists m.HasSameMetadataDefinitionAs usedMembers ]

// both tests are explicit, so a pull request does not run them. The workflow fsharp.yml does, once a week
[<Fact(Explicit = true)>]
let PublicMembers_AreAllCalledFromFSharp () =
    let names = [ for publicType in publicTypes do for name, isUsed in namesOf publicType -> publicType, name, isUsed ]
    let unused = [ for publicType, name, isUsed in names do if not isUsed then publicType, name ]
    let known = List.map fst exceptions
    let missing = unused |> List.filter (fun (_, name) -> not (List.contains name known))
    let lines = missing |> List.map (fun (publicType, name) -> $"{name}\n    {fileFor publicType}\n")

    let report =
        $"{missing.Length} of {names.Length} public members have no F# test.\n\n"
        + String.concat "\n" lines
        + "\nIf F# cannot call one, add its line to exceptions in EveryMember.fs, with the reason."
    Assert.True(missing.IsEmpty, report)

    // an exception that F# calls by now, or that is gone or has another name
    let old = known |> List.except (List.map snd unused)
    Assert.True(old.IsEmpty, "Remove from exceptions in EveryMember.fs: " + String.concat ", " old)

[<Fact(Explicit = true)>]
let Packages_AreAllBesideTheTests () =
    // without them, the test above would have nothing to look for
    Assert.InRange(packages.Length, 5, 100)
    Assert.InRange(publicTypes.Length, 100, 10_000)
