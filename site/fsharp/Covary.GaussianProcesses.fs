open Covary.GaussianProcesses
open Covary.GaussianProcesses.Kernels

let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0; 6.0; 7.0 |]
let y = [| 0.1; 0.9; 0.8; 0.2; -0.8; -0.9; -0.2; 0.7 |]

let model = GaussianProcess(Rbf(lengthScale = 1, variance = 1), noiseVariance = 0.01)
let prediction = model.Fit(x, y).Predict(2.5)
printfn $"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}"   // 0.56 +- 0.12
