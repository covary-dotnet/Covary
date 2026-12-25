using Covary.Site.Docs.Library;
using Covary.Site.Docs.Library.Parts;
using Covary.Site.Shared.Code;

namespace Covary.Site.Tests.Docs.Library;

public class SignatureTests
{
    [Theory]
    [InlineData("void Stop() { }", "Stop(|)")]
    [InlineData("int Size { get; set; }", "Size|{ get; set; }")]
    [InlineData("int this[int row, int column] { get => 1; set { } }", "this[|int row,|int column]|{ get; set; }")]
    [InlineData("void Fit(Func<int, int> f, int[] x, int n = 1) { }", "Fit(|Func<int, int> f,|int[] x,|int n = 1)")]
    [InlineData("void Fill(List<(int Row, int Column)> at, int x) { }", "Fill(|List<(int Row, int Column)> at,|int x)")]
    [InlineData("static bool operator <(Box a, Box b) => true;", "operator|<(|Box a,|Box b)")]
    [InlineData("void Add<T>(T a, T b) where T : struct { }", "Add<T>(|T a,|T b)|where|T|:|struct")]
    public void Split_WhenGivenAMember_KeepsEachParameterWhole(string code, string pieces)
    {
        // C# wants both of < and >
        var twin = code.Contains("operator") ? "public static bool operator >(Box a, Box b) => true;" : "";
        var type = LibraryReader.Read(
            [("Covary.Shapes/Box.cs", $"namespace Covary.Shapes; public class Box {{ public {code} {twin} }}")])[0];

        // the first member is the constructor
        var member = type.Groups[0].Members[1];

        Assert.Equal(
            pieces.Split('|'),
            Signature.Split(member.Signature.Skip(member.NameAt)).Select(WriteText));
    }

    private static string WriteText(IEnumerable<CodePart> parts) => string.Concat(parts.Select(part => part.Text));
}
