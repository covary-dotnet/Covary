# Covary.Data

Reads CSV files into your own types, for .NET 10 and 11.

```csharp
using Covary.Data;

using var file = new StringReader("""
    x,y
    1,0.5
    2,
    3,1.5
    """);

var points = Csv.Read(file, row => (X: row.Int("x"), Y: row.DoubleOrNull("y"))).ToList();
Console.WriteLine(points.Count);                     // 3
Console.WriteLine(points.Count(p => p.Y is null));   // 1
```

For a file on disk, pass its path: `Csv.Read("points.csv", ...)`.

A missing or badly written value is an error that names the record and the column. To allow a missing one, use the method that ends in `OrNull`.

| To read | Use |
| --- | --- |
| Numbers | `Double`, `Int`, `GroupedDouble` for 1,250.5 |
| Text | `String` |
| Dates such as 2024-03-01 | `Date` |
| Times such as 2024-03-01T09:30:00Z | `Timestamp` |
| Anything else | `Convert`, with a function of your own |

For other texts that mean missing, pass `missing: "n/a"` to `Read`. For other separators or very large files, use [CsvHelper](https://www.nuget.org/packages/CsvHelper) or [Sep](https://www.nuget.org/packages/Sep).
