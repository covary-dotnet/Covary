# Benchmarks

`Covary.Benchmarks` times Covary alone, to compare one version with the next. `Covary.Comparison` times it beside Math.NET Numerics 5.0.0 and Tuna 0.8.0. The rivals are packages of that project only, so nothing in `src` can depend on them.

## Compare a branch with main

Commit first, and then name the benchmarks to time. Any part of a name will do that begins after a dot:

```sh
dotnet run benchmarks/CompareWithMain.cs -- Matrix Fourier
```

It times the branch and the point where it left main, in turns, and prints a table with both times and their ratio. Put the benchmark of a new method in a file of its own: main cannot build that file, so it is left out, and the rest is still timed. On GitHub the machine is quieter, and has an Intel or AMD processor. The name of the branch that you push says what to time:

```sh
git push origin HEAD:refs/heads/time/Matrix+Fourier
```

The table is in the summary of the run, under Actions. A run stops after 15 minutes, so time a few benchmarks at once. Delete the branch afterwards:

```sh
git push origin --delete time/Matrix+Fourier
```

Trust a difference if all 8 rounds agree and it is more than a few percent. With 12 benchmarks, chance alone makes all rounds of one agree in 1 run of 11.

## Compare the answers of a branch with those of main

```sh
dotnet run benchmarks/CompareAnswers.cs
```

This asks both the same questions, plain and hard, and lists the answers that changed, with input that you can paste into a test. Most of the right answers are known beforehand, so it also says which side is right. Commit first. On GitHub it runs for each pull request that changes `src/Covary.Numerics`. The questions are in `Covary.Answers/Areas`, and a new class there is all that another part of Covary needs.

## Time one part of Covary

This says how long a Cholesky factorisation takes, and how that grows with the size:

```sh
dotnet run -c Release --project benchmarks/Covary.Benchmarks -- --filter '*CholeskyBenchmarks.Factorize'
```

`--list flat` in place of the filter shows the names of all of them.

## Compare Covary with the others

Close everything else, plug in the charger, and run this from the root of the repository. It takes about 40 minutes, and the machine must not be used meanwhile:

```sh
dotnet run -c Release --project benchmarks/Covary.Comparison
```

It checks that all the answers agree, times everything, and prints a table with the median, the shortest and the longest of 10 runs. If nothing failed, it writes the same numbers to `benchmarks/comparison.json`, with the date, the machine and the versions. It only starts on a commit of main, without changes in `src`, `benchmarks` or `Directory.Build.props`, so that everybody can find the version that was timed. Three shorter runs, which write no file:

```sh
dotnet run -c Release --project benchmarks/Covary.Comparison -- check
dotnet run -c Release --project benchmarks/Covary.Comparison -- check quick
dotnet run -c Release --project benchmarks/Covary.Comparison -- --filter '*Fourier*' --job Dry
```

The first only checks the answers, which takes a minute or more. The second leaves out the matrices above 128 rows and takes a few seconds, so CI runs it for every pull request. The third runs the Fourier transforms once and then checks their answers, and its times mean nothing.

### With MKL

Math.NET can hand its matrices and Fourier transforms to Intel's MKL. That package has a stable version for Numerics 5 on Windows only, with an Intel or AMD processor, and is 89 MB, so it is left out unless you ask. In PowerShell:

```powershell
$env:COVARY_COMPARE_MKL = "true"
dotnet run -c Release --project benchmarks/Covary.Comparison
```

This adds two columns. It cannot run on a Mac with Apple silicon.

### What makes it fair

- Every library gets the same numbers, already in its own types, and has to leave them as they were. `Libraries/` has one file for each, with every call that is timed.
- Covary uses one thread. The others use several for large work, so each is shown with one thread and with its own default.
- All of them are asked for the same: Q as well as R, vectors as well as values, and a Fourier transform without scaling.
- The answers have to agree to 1e-9 of the largest number in each, and each probability to 1e-9 of itself. Random samples need the right mean and variance, and the right share below -2, -1, 0, 1 and 2.

The times are for one machine, and say nothing about which library is more accurate. Some differences are left, and you should know them:

- `Qr` in Covary scales and reorders the columns first, so its Q and R are not those of the others. Only the solution is compared.
- `Lu.Solve` in Covary solves again for what the first answer missed, and estimates the error that is left. The others solve once. `Cholesky` and `Qr` in Covary also estimate how much rounding can grow, which is part of their time.
- `LinearRegression` in Covary also checks that the inputs are independent, with a second QR, and works out R^2. The others give the coefficients and the residuals. Math.NET also has a faster method, the normal equations, which loses more digits. Tuna has no regression, so the one timed here is written around its QR.
- Covary checks its input for NaN and infinity. That is part of its time.
- Covary and Math.NET draw normal samples from a `System.Random`. Tuna has its own interface for generators, so it uses its PCG64.
- Every call makes a new result. Math.NET transforms in place, so its time includes a copy, and Tuna can reuse memory and Fourier plans. The rivals' regression times include adding the column of ones.
- The eigenvalues and singular values stop at 512, because the method in Covary takes too long at 1024 to repeat it. The others would manage.
