open System.IO
open Covary.Data

let file = new StringReader("x,y\n1,0.5\n2,\n3,1.5")

let points = Csv.Read(file, fun row -> row.Int("x"), row.DoubleOrNull("y")) |> Seq.toList
let missing = points |> List.filter (fun (_, y) -> not y.HasValue)
printfn $"{points.Length}"    // 3
printfn $"{missing.Length}"   // 1
