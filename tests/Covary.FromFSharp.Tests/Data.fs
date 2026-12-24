module Covary.FromFSharp.Tests.Data

open System
open System.IO
open Xunit
open Covary.Data

type Reading =
    { Station: string
      Level: float option
      Day: DateOnly }

let text = "station,level,day\nnorth,1.5,2024-03-01\nsouth,,2024-03-02\n"

/// One row of a file with the columns a and b, read with map.
let one (values: string) (map: CsvRow -> 'T) = Csv.Read(new StringReader("a,b\n" + values), map) |> Seq.exactlyOne

[<Fact>]
let CsvRead_IntoARecordOfFSharp_TurnsAGapIntoNone () =
    let readings =
        Csv.Read(
            new StringReader(text),
            fun row ->
                { Station = row.String "station"
                  Level = Option.ofNullable (row.DoubleOrNull "level")
                  Day = row.Date "day" })
        |> Seq.toList

    Assert.Equal<Reading list>(
        [ { Station = "north"; Level = Some 1.5; Day = DateOnly(2024, 3, 1) }
          { Station = "south"; Level = None; Day = DateOnly(2024, 3, 2) } ],
        readings)

[<Fact>]
let CsvRead_FromAFileWithATextForMissing_ReadsBoth () =
    let path = Path.GetTempFileName()
    try
        File.WriteAllText(path, "a,b\n1,n/a\n")
        let values = Csv.Read(path, (fun row -> row.Int "a", row.DoubleOrNull "b"), missing = [| "n/a" |]) |> Seq.toList

        // or without the name, as params
        Assert.Equal<(int * Nullable<float>) list>([ 1, Nullable() ], values)
        Assert.Equal(1, Csv.Read(path, (fun row -> row.IntOrNull "b"), "n/a", "-") |> Seq.length)
    finally
        File.Delete path

[<Fact>]
let CsvRow_WithEveryMethod_ReadsItsColumn () =
    Assert.Equal(1.5, one "1.5,2" _.Double("a"))
    Assert.Equal(2, one "1.5,2" _.Int("b"))
    Assert.Equal(1250.5, one "\"1,250.5\",2" _.GroupedDouble("a"))
    Assert.Equal(DateTimeOffset(2024, 3, 1, 9, 30, 0, TimeSpan.Zero), one "2024-03-01T09:30:00Z,2" _.Timestamp("a"))
    Assert.Equal(Guid.Empty, one $"{Guid.Empty},2" _.Convert("a", fun text -> Guid.Parse text))

[<Fact>]
let CsvRow_AtAGap_GivesAnEmptyNullable () =
    Assert.False((one ",2" _.IntOrNull("a")).HasValue)
    Assert.False((one ",2" _.GroupedDoubleOrNull("a")).HasValue)
    Assert.False((one ",2" _.DateOrNull("a")).HasValue)
    Assert.False((one ",2" _.TimestampOrNull("a")).HasValue)
    Assert.False((one ",2" _.ConvertOrNull("a", fun text -> Guid.Parse text)).HasValue)
    Assert.Null(one ",2" _.StringOrNull("a"))
    Assert.Throws<InvalidDataException>(fun () -> one ",2" _.Double("a") |> ignore) |> ignore
