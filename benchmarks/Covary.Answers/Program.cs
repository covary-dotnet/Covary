// Asks this version of Covary every question of Areas/ and writes each to a file, with its answer on the next line.
// benchmarks/CompareAnswers.cs runs it once with main and once with the branch
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Covary.Answers;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var options = new JsonSerializerOptions { NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals };
using var file = new StreamWriter(args[0]) { AutoFlush = true };

// found by their type, because an area that this version cannot build is left out
var areas = typeof(IArea).Assembly.GetTypes().Where(type => type.IsAssignableTo(typeof(IArea)) && type.IsClass);
foreach (var type in areas.OrderBy(type => type.Name, StringComparer.Ordinal))
{
    var area = (IArea)Activator.CreateInstance(type)!;
    foreach (var question in area.Questions())
    {
        file.WriteLine(question.Code);
        file.WriteLine(JsonSerializer.Serialize(question.Answer(area.Name), options));
    }
}
