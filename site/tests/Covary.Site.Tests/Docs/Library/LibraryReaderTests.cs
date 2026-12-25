using Covary.Site.Docs.Library;
using Covary.Site.Shared.Code;

namespace Covary.Site.Tests.Docs.Library;

public class LibraryReaderTests
{
    [Theory]
    [InlineData("public int Count { get; private set; }", "int Count")]
    [InlineData("public string? Title { get; set; }", "string? Title { get; set; }")]
    [InlineData("public T this[int index] => default!;", "T this[int index]")]
    [InlineData("public static Box<T> From(params T[] values) => null!;", "static Box<T> From(params T[] values)")]
    [InlineData("public static Box<T> operator +(Box<T> a, T b) => a;", "Box<T> operator +(Box<T> a, T b)")]
    [InlineData("public static implicit operator Box<T>(T value) => null!;", "implicit operator Box<T>(T value)")]
    [InlineData("public bool TryGet(out T value) => throw null!;", "bool TryGet(out T value)")]
    [InlineData("public void Add<TY>(TY y) where TY : struct { }", "void Add<TY>(TY y) where TY : struct")]
    [InlineData("public void Paint(Color color = Color.Red) { }", "void Paint(Color color = Color.Red)")]
    [InlineData("public virtual void Open() { }", "virtual void Open()")]
    public void Read_WhenGivenAMember_WritesItsSignature(string code, string signature)
    {
        var type = ReadFirst($$"""
            namespace Covary.Shapes;
            public class Box<T> { private Box() { } {{code}} }
            public enum Color { Red }
            """);

        Assert.Equal(signature, Assert.Single(SignaturesOf(type)));
    }

    [Fact]
    public void Read_WhenGivenMembers_KnowsWhereTheNameStarts()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public class Box<T>
            {
                public Box(int size) { }
                public static int Size { get; set; }
                public T this[int index] => default!;
                public T Fill<TOther>(TOther value) => default!;
                public static Box<T> operator +(Box<T> a, Box<T> b) => a;
                public static implicit operator T[](Box<T> box) => [];
            }
            """);

        Assert.Equal(
            [
                "Box(int size)",
                "Size { get; set; }",
                "this[int index]",
                "Fill<TOther>(TOther value)",
                "operator +(Box<T> a, Box<T> b)",
                "implicit operator T[](Box<T> box)",
            ],
            Assert.Single(type.Groups).Members.Select(member => Write(member.Signature.Skip(member.NameAt))));
    }

    [Theory]
    [InlineData("static class Sizes { public static int Small() => 1; }", "static class Sizes", "int Small()")]
    [InlineData(
        "abstract class Shape<T> where T : struct { private Shape() { } public abstract T Area(); }",
        "abstract class Shape<T> where T : struct",
        "abstract T Area()")]
    [InlineData(
        "class Problem : Exception { public int Code => 1; private Problem() { } }",
        "class Problem : Exception",
        "int Code")]
    [InlineData("enum Color { Red }", "enum Color", "Red")]
    public void Read_WhenGivenAType_WritesItsDeclarationAndItsMember(string code, string declaration, string member)
    {
        var type = ReadFirst($"namespace Covary.Shapes;\npublic {code}");

        Assert.Equal(declaration, Write(type.Declaration));
        Assert.Equal(member, Assert.Single(SignaturesOf(type)));
    }

    [Fact]
    public void Read_WhenMembersAreExtensions_SaysWhatTheyAreCalledOn()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public static class Averages
            {
                extension<T>(ReadOnlySpan<T> values) where T : IComparable<T>
                {
                    /// <summary>The middle value.</summary>
                    public T Median() => default!;

                    /// <summary>Half of <see cref="Median"/>.</summary>
                    public T Half => default!;

                    internal T Hidden => default!;
                }
            }
            """);

        var group = Assert.Single(type.Groups);
        Assert.Equal("ReadOnlySpan<T> values where T : IComparable<T>", Write(group.Receiver!));
        Assert.Equal(["T Median()", "T Half"], SignaturesOf(type));
        Assert.Equal(
            """Half of <a href="/library/shapes/averages/#Median"><code>Median</code></a>.""",
            group.Members[1].Comment.Summary);
    }

    [Fact]
    public void Read_WhenTheTypeIsARecord_DescribesEachPropertyOnce()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            /// <summary>Where a circle is.</summary>
            /// <param name="Radius">In metres.</param>
            public sealed record Circle(double Radius) : IComparable<Circle>
            {
                public int CompareTo(Circle? other) => 0;
            }
            """);

        Assert.Equal("record Circle : IComparable<Circle>", Write(type.Declaration));
        Assert.Equal(
            ["Circle(double Radius)", "double Radius { get; init; }", "int CompareTo(Circle? other)"],
            SignaturesOf(type));
        Assert.Equal(["", "In metres.", ""], type.Groups[0].Members.Select(member => member.Comment.Summary));
        Assert.Empty(type.Groups[0].Members[0].Comment.Parameters);
    }

    [Fact]
    public void Read_WhenEditorsHideAMember_LeavesItOut()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public class Path
            {
                [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
                public void ForTheCompiler() { }

                [System.Obsolete]
                public void Draw() { }
            }
            """);

        Assert.Equal(["Path()", "void Draw()"], SignaturesOf(type));
    }

    [Fact]
    public void Read_WhenAClassHasAPrimaryConstructor_DescribesItsParametersThere()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            /// <summary>A square.</summary>
            /// <param name="side">In metres.</param>
            public class Square(double side) { public double Area => side * side; }
            """);

        var constructor = type.Groups[0].Members[0].Comment;
        Assert.Equal("", constructor.Summary);
        Assert.Equal(("side", "In metres."), Assert.Single(constructor.Parameters));
        Assert.Empty(type.Comment.Parameters);
    }

    [Fact]
    public void Read_WhenAClassIsInSeveralFiles_StartsWithItsMainFile()
    {
        var types = LibraryReader.Read(
        [
            ("Covary.Shapes/Plot.Axes.cs", "namespace Covary.Shapes; partial class Plot { public void Axes() { } }"),
            ("Covary.Shapes/Plot.cs", "namespace Covary.Shapes; public partial class Plot { public void Line() { } }"),
        ]);

        var plot = Assert.Single(types);
        Assert.Equal("Covary.Shapes/Plot.cs", plot.File);
        Assert.Equal(["Plot()", "void Line()", "void Axes()"], SignaturesOf(plot));
    }

    [Fact]
    public void Read_WhenACommentIsInherited_CopiesIt()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public class Circle : IShape
            {
                private Circle() { }

                public double Area => 0;

                /// <summary>Of a part.</summary>
                /// <inheritdoc cref="IShape.Area" path="/remarks" />
                public double AreaOf(double angle) => 0;

                /// <inheritdoc />
                public double Width() => 0;
            }
            public interface IShape
            {
                /// <summary>In square metres.</summary>
                /// <remarks>Never below 0.</remarks>
                double Area { get; }

                /// <summary>From left to right.</summary>
                double Width();
            }
            """);

        Assert.Equal("class Circle : IShape", Write(type.Declaration));
        Assert.Equal(
            [("In square metres.", "Never below 0."), ("Of a part.", "Never below 0."), ("From left to right.", "")],
            type.Groups[0].Members.Select(member => (member.Comment.Summary, member.Comment.Remarks)));
    }

    [Fact]
    public void Read_WhenParametersAreInherited_LeavesOutTheOnesThatTheMethodDoesNotHave()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public static class Area
            {
                /// <param name="width">In metres.</param>
                /// <param name="height">In metres too.</param>
                public static double OfRectangle(double width, double height) => width * height;

                /// <inheritdoc cref="OfRectangle" path="/param" />
                public static double OfSquare(double width) => width * width;
            }
            """);

        Assert.Equal(("width", "In metres."), Assert.Single(type.Groups[0].Members[1].Comment.Parameters));
    }

    [Fact]
    public void Read_WhenAnOverrideHasNoComment_TakesTheOneOfItsBase()
    {
        var circle = ReadFirst("""
            namespace Covary.Shapes;
            public class Circle : Shape
            {
                private Circle() { }
                public override double Area => 0;
                public override double Width() => 0;
            }
            public abstract class Shape
            {
                /// <summary>In square metres.</summary>
                public abstract double Area { get; }

                /// <summary>From left to right.</summary>
                public abstract double Width();
            }
            """);

        Assert.Equal(
            ["In square metres.", "From left to right."],
            circle.Groups[0].Members.Select(member => member.Comment.Summary));
    }

    [Fact]
    public void Read_WhenACommentHasTags_WritesHtml()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            /// <summary>
            /// Is a &lt; b? See <see cref="Compare(int)"/>
            /// and <see cref="Other{T}.Go"/>.
            /// </summary>
            /// <remarks>One.<para>Two.</para></remarks>
            /// <example><code>a &lt; b</code></example>
            public static class Order
            {
                public static void Compare(double a) { }

                /// <exception cref="ArgumentException">Not a number.</exception>
                public static void Compare(int a) { }
            }
            public class Other<T> { public void Go() { } }
            """);

        const string first = """<a href="/library/shapes/order/#Compare-2"><code>Compare</code></a>""";
        const string second = """<a href="/library/shapes/other/#Go"><code>Other&lt;T&gt;.Go</code></a>""";
        Assert.Equal($"Is a &lt; b? See {first}\n    and {second}.", type.Comment.Summary);
        Assert.Equal("Is a < b? See Compare and Other<T>.Go.", type.Comment.Description);
        Assert.Equal("One.<p>Two.</p>", type.Comment.Remarks);
        Assert.Equal("<pre><code>a &lt; b</code></pre>", type.Comment.Example);
        Assert.Equal(
            ("<code>ArgumentException</code>", "Not a number."),
            Assert.Single(type.Groups[0].Members[1].Comment.Exceptions));
    }

    [Fact]
    public void Read_WhenTwoTypesShareAName_GivesEachAnAddress()
    {
        var types = LibraryReader.Read(
        [
            ("Covary.Shapes/Solids/IBox.cs", """
                namespace Covary.Shapes.Solids;
                public interface IBox<T> { }
                public interface IBox { }
                internal interface IHidden { }
                """),
        ]);

        Assert.Equal(
            ["/library/shapes/solids/i-box/", "/library/shapes/solids/i-box-1/"],
            types.Select(type => type.Address));
        Assert.Equal(("Covary.Shapes", "Solids"), (types[0].Package, types[0].Area));
    }

    [Theory]
    [InlineData("""/// <summary>Below <paramref name="a"/>.</summary>""", "paramref")]
    [InlineData("""/// <summary>One <see cref="Order">word</see>.</summary>""", "see")]
    [InlineData("""/// <seealso cref="Order"/>""", "seealso")]
    [InlineData("""/// <inheritdoc cref="Order" path="/param[@name='a']"/>""", "inheritdoc")]
    [InlineData("""/// <summary><see cref="Missing"/></summary>""", "Missing")]
    public void Read_WhenACommentWouldLoseWords_NamesTheTag(string comment, string tag)
    {
        var error = Assert.Throws<InvalidOperationException>(() => ReadFirst($$"""
            namespace Covary.Shapes;
            /// <summary>An order.</summary>
            public static class Order
            {
                {{comment}}
                public static void Compare(double a) { }
            }
            """));

        Assert.Contains(tag, error.Message);
    }

    [Theory]
    [InlineData("public class Box { public enum Kind { Open } }")]
    [InlineData("public delegate double Curve(double x);")]
    public void Read_WhenATypeWouldHaveNoPage_ThrowsInvalidOperationException(string code)
    {
        Assert.Throws<InvalidOperationException>(() => ReadFirst($"namespace Covary.Shapes;\n{code}"));
    }

    [Fact]
    public void Read_WhenMembersShareAName_GivesEachAnId()
    {
        var type = ReadFirst("""
            namespace Covary.Shapes;
            public class Box(int size)
            {
                public int this[int index] => size;
                public void Add() { }
                public void Add(int item) { }
                public static Box operator +(Box a, Box b) => a;
            }
            """);

        Assert.Equal(
            ["ctor", "this", "Add", "Add-2", "op_Addition"],
            type.Groups[0].Members.Select(member => member.Id));
    }

    [Fact]
    public void Read_WhenATypeIsUnknown_NamesTheLine()
    {
        var error = Assert.Throws<InvalidOperationException>(
            () => ReadFirst("namespace Covary.Shapes;\npublic class Circle : Shape { }"));

        Assert.Contains("Covary.Shapes/Code.cs(2,23)", error.Message);
    }

    [Theory]
    [InlineData("<Project />", "```csharp\nvar x = 1;\n```", "Covary.Shapes.csproj has no Description")]
    [InlineData("<Project><Description>Shapes.</Description></Project>", "Shapes.", "README of Covary.Shapes")]
    public void ReadPackages_WhenAPageWouldMissAPart_NamesThePackage(string project, string readme, string message)
    {
        var folder = Directory.CreateTempSubdirectory();
        var package = folder.CreateSubdirectory("Covary.Shapes").FullName;
        File.WriteAllText(Path.Combine(package, "Covary.Shapes.csproj"), project);
        File.WriteAllText(Path.Combine(package, "README.md"), readme);
        File.WriteAllText(Path.Combine(package, "Box.cs"), "namespace Covary.Shapes; public class Box { }");

        var error = Assert.Throws<InvalidOperationException>(() => LibraryReader.ReadPackages(folder.FullName));

        folder.Delete(recursive: true);
        Assert.Contains(message, error.Message);
    }

    /// <summary>The first type in some C#, by its name.</summary>
    private static LibraryType ReadFirst(string code) => LibraryReader.Read([("Covary.Shapes/Code.cs", code)])[0];

    private static IEnumerable<string> SignaturesOf(LibraryType type) =>
        type.Groups.SelectMany(group => group.Members).Select(member => Write(member.Signature));

    private static string Write(IEnumerable<CodePart> parts) => string.Concat(parts.Select(part => part.Text));
}
