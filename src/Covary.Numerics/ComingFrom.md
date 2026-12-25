# Coming from Math.NET, NumPy or SciPy

What people do most, side by side, and then [what differs without an error](#what-differs-without-an-error). Every call was run with Math.NET Numerics 5.0.0, NumPy 2.5, SciPy 1.18 and scikit-learn 1.9, and "None" means that the library has nothing for it.

In the tables:

- **Matrices:** `a` is square, `s` is a covariance of the same size, and `tall` has more rows than columns. `h` is complex and equals its conjugate transpose, and `z` is any square complex one. `diagonals` has the diagonals of `a` as its rows, with the upper one first, and `sparse` is `a` as a `SparseMatrix` or a `csc_array`.
- **Vectors:** `b`, `c`, `start`, `lower` and `upper`, and `w`, which is complex.
- **Arrays of numbers:** `x`, `y`, `values`, `first`, `second` and `third`.
- **Functions:** `f` and `cost`.
- **With gaps:** `before` and `after` are equally long, with `null` for a missing value in C#, and NaN in NumPy.
- **For regression:** `answers` is an array of yes or no, and `counts` is one of whole numbers. `errors` has the standard error of each `y`, and `weights` has 1 / error^2.
- **In Python:** `stats`, `special`, `optimize`, `integrate`, `interpolate` and `differentiate` are modules of SciPy, and `LogisticRegression` and `PoissonRegressor` are from `sklearn.linear_model`.

## Linear algebra

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| solve a * x = b. If `b` is a matrix, each of its columns is a problem of its own | `a.Solve(b)` | `np.linalg.solve(a, b)` | `Lu<double>.Factorize(a).Solve(b)` |
| least squares | `tall.QR().Solve(c)` | `np.linalg.lstsq(tall, c)[0]` | `Qr<double>.Factorize(tall).SolveClosest(c)` |
| least squares, with no answer below 0 | None | `scipy.optimize.nnls(tall, c)[0]` | `NonNegativeLeastSquares.SolveClosest(tall, c)` |
| solve z * x = w, with complex numbers. [Least squares](#least-squares-with-complex-numbers) takes one more step | `z.Solve(w)` | `np.linalg.solve(z, w)` | `Lu<Complex>.Factorize(z).Solve(w)` |
| inverse | `a.Inverse()` | `np.linalg.inv(a)` | `a.PseudoInverse()`, also for a singular matrix. To solve equations, use `Lu` |
| determinant | `a.Determinant()` | `np.linalg.det(a)` | `Lu<double>.Factorize(a).Determinant` |
| eigenvalues of a symmetric matrix | `a.Evd().EigenValues` | `np.linalg.eigvalsh(a)` | `SymmetricEigen<double>.Factorize(a).Values` |
| eigenvalues of a complex Hermitian matrix | `h.Evd().EigenValues` | `np.linalg.eigvalsh(h)` | `HermitianEigen.Factorize(h).Values` |
| eigenvalues of a * x = value * s * x, with a symmetric | None | `scipy.linalg.eigh(a, s, eigvals_only=True)` | `GeneralizedSymmetricEigen<double>.Factorize(a, s).Values` |
| singular values | `a.Svd().S` | `np.linalg.svdvals(a)` | `Svd<double>.Factorize(a).Values` |
| condition number | `a.ConditionNumber()` | `np.linalg.cond(a)` | `Svd<double>.Factorize(a).ConditionNumber` |
| matrix exponential. `Matrix<double>.Exp(a)` in Math.NET and `np.exp(a)` are e^x of each entry | None | `scipy.linalg.expm(a)` | `a.Exponential()` |
| matrix product | `a * a` | `a @ a` | `a * a` |
| product entry by entry | `a.PointwiseMultiply(a)` | `a * a` | `a.PointwiseMultiply(a)` |
| sparse matrix from its entries | `Matrix<double>.Build.SparseOfIndexed(2, 2, [(0, 0, 4.0), (1, 1, 3.0)]) * b` | `scipy.sparse.csr_array(([4, 3], ([0, 1], [0, 1]))) @ b` | `SparseMatrix<double>.Create(2, 2, [(0, 0, 4), (1, 1, 3)]) * b` |
| solve a * x = b, large and sparse | `a.SolveIterative(b, new MathNet.Numerics.LinearAlgebra.Double.Solvers.BiCgStab())` | `scipy.sparse.linalg.cg(a, b)[0]` | `new ConjugateGradient<double>(1e-8, 1000).Solve(x => a * x, b).X`, if a is symmetric and positive definite |
| the same, and not symmetric | `a.SolveIterative(b, new MathNet.Numerics.LinearAlgebra.Double.Solvers.BiCgStab())` | `scipy.sparse.linalg.gmres(a, b)[0]` | `new Gmres<double>(1e-8, 1000).Solve(x => a * x, b).X` |
| solve a * x = b, sparse, without steps | None in this package | `scipy.sparse.linalg.spsolve(sparse, b)` | `SparseCholesky<double>.Factorize(sparse).Solve(b)`, if it is symmetric and positive definite |
| the same, and not symmetric | None in this package | `scipy.sparse.linalg.splu(sparse).solve(b)` | `SparseLu<double>.Factorize(sparse).Solve(b)` |
| solve a * x = b, with a band around the diagonal | None in this package | `scipy.linalg.solve_banded((1, 1), diagonals, b)` | `BandedLu<double>.Factorize(BandedMatrix<double>.Create(a.Rows, below: 1, above: 1, (i, j) => a[i, j])).Solve(b)` |

## Statistics and regression

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| standard deviation, from a sample | `values.StandardDeviation()` | `np.std(values, ddof=1)` | `values.SampleStandardDeviation()` |
| leave out the missing values of a list | None | `before[~np.isnan(before)]` | `[.. before.OfType<double>()]` |
| leave out pairs or records with a missing value, as `dropna` does in pandas | None | `np.c_[before, after][~np.isnan(before + after)]` | `before.Zip(after).SkipMissing(p => p.First, p => p.Second).Kept` |
| quantile | `values.QuantileCustom(0.25, QuantileDefinition.R7)` | `np.quantile(values, 0.25)` | `values.Quantile(0.25)` |
| Pearson's correlation | `Correlation.Pearson(x, y)` | `np.corrcoef(x, y)[0, 1]` | `x.Correlation(y)` |
| Spearman's correlation | `Correlation.Spearman(x, y)` | `stats.spearmanr(x, y).statistic` | `x.SpearmanCorrelation(y)` |
| Kendall's correlation, tau-b | None | `stats.kendalltau(x, y).statistic` | `x.KendallCorrelation(y)` |
| the same, with a p-value | None | `stats.kendalltau(x, y).pvalue` | `HypothesisTest.Kendall(x, y, new Random(1)).PValue` |
| fit a line | `Fit.Line(x, y).B` | `stats.linregress(x, y).slope` | `LinearRegression.Fit(x, y).Slopes[0]` |
| fit a line to points with errors | `WeightedRegression.Weighted(x.Select(v => new[] { v }).ToArray(), y, weights, true)[1]` | `optimize.curve_fit(lambda x, a, b: a + b * x, x, y, sigma=errors)[0][1]` | `LinearRegression.Fit(x, y, errors).Slopes[0]` |
| logistic regression | None | `LogisticRegression(C=np.inf).fit(np.c_[x], answers).coef_[0, 0]` | `LogisticRegression.Fit(x, answers).Slopes[0]` |
| Poisson regression, for counts | None | `PoissonRegressor(alpha=0).fit(np.c_[x], counts).coef_[0]` | `PoissonRegression.Fit(x, counts).Slopes[0]` |
| fit a curve | `Fit.Curve(x, y, (a, b, x) => a * Math.Exp(-b * x), 5, 0.5).P0` | `optimize.curve_fit(lambda x, a, b: a * np.exp(-b * x), x, y, [5, 0.5])[0][0]` | `NonlinearRegression.Fit(x, y, (x, p) => p[0] * Dual.Exp(-p[1] * x), [5, 0.5]).Parameters[0]` |
| t-test of two groups | None | `stats.ttest_ind(first, second, equal_var=False).pvalue` | `HypothesisTest.WelchT(first, second).PValue` |
| 95% interval for the difference between two means | None | `stats.ttest_ind(first, second, equal_var=False).confidence_interval(0.95)` | `ConfidenceInterval.ForDifferenceOfMeans(first, second, 0.95)` |
| Mann-Whitney test | None | `stats.mannwhitneyu(first, second).pvalue` | `HypothesisTest.MannWhitney(first, second).PValue` |
| one-way analysis of variance | None | `stats.f_oneway(first, second, third).pvalue` | `HypothesisTest.OneWayAnova([first, second, third]).PValue` |
| chi-squared test of a table | None | `stats.chi2_contingency(table, correction=False).pvalue` | `HypothesisTest.ChiSquaredIndependence(table).PValue` |
| Fisher's exact test of a 2 by 2 table | None | `stats.fisher_exact(table).pvalue` | `HypothesisTest.FisherExact(table).PValue` |
| paired yes or no: 7 changed to no, 10 to yes (McNemar) | None | `stats.binomtest(7, 17).pvalue` | `HypothesisTest.McNemar(7, 10).PValue` |
| 95% interval for a share, from 30 of 1,000 | None | `stats.binomtest(30, 1000).proportion_ci()` | `ConfidenceInterval.ForProportion(30, 1000, 0.95)` |

## Distributions

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| probability of 180 or less | `Normal.CDF(170, 10, 180)` | `stats.norm.cdf(180, 170, 10)` | `Normal.FromStandardDeviation(170, 10).CumulativeProbability(180)` |
| the value that 95% are below | `Normal.InvCDF(170, 10, 0.95)` | `stats.norm.ppf(0.95, 170, 10)` | `Normal.FromStandardDeviation(170, 10).Quantile(0.95)` |
| density | `Normal.PDF(170, 10, 180)` | `stats.norm.pdf(180, 170, 10)` | `Normal.FromStandardDeviation(170, 10).Density(180)` |
| probability of exactly 3 | `Binomial.PMF(0.4, 10, 3)` | `stats.binom.pmf(3, 10, 0.4)` | `new Binomial(10, 0.4).Probability(3)` |
| 95% credible interval for a share, after 7 of 10 and a uniform prior | `new[] { 0.025, 0.975 }.Select(p => Beta.InvCDF(8, 4, p))` | `stats.beta(8, 4).interval(0.95)` | `new[] { 0.025, 0.975 }.Select(new Beta(8, 4).Quantile)` |
| probability that a variance is above 4, after an inverse gamma posterior with a shape of 3 and a scale of 2 | `1 - InverseGamma.CDF(3, 2, 4)` | `stats.invgamma.sf(4, 3, scale=2)` | `new Gamma(shape: 3, rate: 2).CumulativeProbability(1 / 4.0)`, because 1 / variance is a gamma |
| 3 successes or fewer in the next 10 trials, after 7 of 10 and a uniform prior | `BetaBinomial.CDF(10, 8, 4, 3)` | `stats.betabinom.cdf(3, 10, 8, 4)` | `new BetaBinomial(10, new Beta(8, 4)).CumulativeProbability(3)` |
| fit to data | `Weibull.Estimate(values).Shape` | `stats.weibull_min.fit(values, floc=0)[0]` | `Weibull.Fit(values).Shape` |
| 1,000 draws | `Normal.Samples(new Random(1), 170, 10).Take(1000)` | `np.random.default_rng(1).normal(170, 10, 1000)` | `Normal.FromStandardDeviation(170, 10).Sample(new Random(1), 1000)` |
| a random number that never changes for a seed | None | `np.random.Generator(np.random.Philox(key=1)).random()` | `new PhiloxRandom(seed: 1).NextDouble()` |
| probability of 4 or less, for a guess of 2 to 8, most likely 3 | `Triangular.CDF(2, 8, 3, 4)` | `stats.triang.cdf(4, 1 / 6, 2, 6)` | `new Triangular(2, 3, 8).CumulativeProbability(4)` |
| probability of 4 or less, for a Rayleigh distribution with a scale of 3 | `Rayleigh.CDF(3, 4)` | `stats.rayleigh.cdf(4, scale=3)` | `new Weibull(shape: 2, scale: 3 * Math.Sqrt(2)).CumulativeProbability(4)` |
| probability of 1.5 or less, for an Erlang distribution of 3 events at a rate of 2 | `Erlang.CDF(3, 2, 1.5)` | `stats.erlang.cdf(1.5, 3, scale=1 / 2)` | `new Gamma(shape: 3, rate: 2).CumulativeProbability(1.5)` |
| probability of rank 3, for a Zipf distribution of 10 ranks with an exponent of 1.2 | `Zipf.PMF(1.2, 10, 3)` | `stats.zipfian.pmf(3, 1.2, 10)` | `new Categorical([.. Enumerable.Range(1, 10).Select(k => Math.Pow(k, -1.2))]).Probability(2)`, because its first position is 0 |

## Calculus and interpolation

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| derivative | `Differentiate.FirstDerivative(f, 2)` | `differentiate.derivative(f, 2).df` | `Derivative.At(f, 2, largestStep: 0.5)` |
| gradient, here of x^2 + y^2. The others estimate it | `Differentiate.FirstPartialDerivative(p => p[0] * p[0] + p[1] * p[1], [3, 4], 0)`, for each input | `optimize.approx_fprime([3, 4], lambda p: p @ p)` | `Gradient.ByReverseMode(p => p.Dot(p), [3, 4]).Gradient` |
| integral | `Integrate.OnClosedInterval(f, 0, 2)` | `integrate.quad(f, 0, 2)[0]` | `Integral.Between(f, 0, 2)` |
| integral to infinity | `Integrate.DoubleExponential(f, 0, double.PositiveInfinity)` | `integrate.quad(f, 0, np.inf)[0]` | `Integral.Between(f, 0, double.PositiveInfinity)` |
| differential equation | `RungeKutta.FourthOrder(1, 0, 2, 1000, (t, y) => -y)[^1]` | `integrate.solve_ivp(lambda t, y: -y, (0, 2), [1], rtol=1e-9, atol=1e-9).y[0, -1]` | `DifferentialEquation.SolveAdaptively((t, y) => -y, 1, (0, 2), 1e-9).Values[^1]` |
| two at once, such as y'' = -y | `RungeKutta.FourthOrder(start, 0, 2, 1000, (t, y) => Vector<double>.Build.Dense([y[1], -y[0]]))[^1]` | `integrate.solve_ivp(lambda t, y: [y[1], -y[0]], (0, 2), start, rtol=1e-9, atol=1e-9).y[:, -1]` | `DifferentialEquation.SolveAdaptively((t, y) => [y[1], -y[0]], start, (0, 2), 1e-9).Values[^1]` |
| a stiff equation, where a part settles far faster | None | `integrate.solve_ivp(lambda t, y: 1e6 * (t - y), (0, 1), [0], method="Radau", rtol=1e-9, atol=1e-9).y[0, -1]`, or `"BDF"` | `DifferentialEquation.SolveStiff((t, y) => 1e6 * (t - y), 0, (0, 1), 1e-9).Values[^1]` |
| conditions at both ends: y'' = -y, 0 at the start and 1 at the end | None | `integrate.solve_bvp(lambda t, y: [y[1], -y[0]], lambda s, e: [s[0], e[0] - 1], [0, 0.5, 1], np.zeros((2, 3)), tol=1e-9).sol(0.5)[0]` | `DifferentialEquation.SolveBoundaryValues((t, y) => [y[1], -y[0]], (s, e) => [s[0], e[0] - 1], t => [0, 0], (0, 1), 1e-9).At(0.5)[0]` |
| straight lines between points | `Interpolate.Linear(x, y).Interpolate(2.5)` | `np.interp(2.5, x, y)` | `LinearInterpolation.Through(x, y).At(2.5)` |
| natural cubic spline | `Interpolate.CubicSpline(x, y).Interpolate(2.5)` | `interpolate.CubicSpline(x, y, bc_type="natural")(2.5)` | `CubicSpline.Natural(x, y).At(2.5)` |
| smooth surface through a grid, with a row for each x | None | `interpolate.RectBivariateSpline([1, 2, 3], [0, 1], tall, kx=2, ky=1)(2.5, 0.5)[0, 0]` | `BicubicSpline.Through([1, 2, 3], [0, 1], tall).At(2.5, 0.5)` |
| smooth surface through scattered points | None | `interpolate.RBFInterpolator([[0, 0], [1, 0], [0, 1], [1, 1]], [0, 0, 0, 1])([[0.5, 0.5]])[0]` | `ThinPlateSpline.Through(Matrix<double>.From([[0, 0], [1, 0], [0, 1], [1, 1]]), [0, 0, 0, 1]).At(0.5, 0.5)` |

`Gradient.ByReverseMode` is `loss.backward()` in PyTorch, and `jax.value_and_grad` in JAX. Keep all the weights in one vector, and take those of a layer with `p[..20]`.

## Special functions

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| Bessel function J of order 1 | `SpecialFunctions.BesselJ(1, 2.5)` | `special.jv(1, 2.5)` | `BesselFunction.J(1, 2.5)` |
| Hankel function, J + i * Y | `SpecialFunctions.HankelH1(1, 2.5)` | `special.hankel1(1, 2.5)` | `new System.Numerics.Complex(BesselFunction.J(1, 2.5), BesselFunction.Y(1, 2.5))` |
| Airy function Ai. SciPy gives Ai, Ai', Bi and Bi' at once | `SpecialFunctions.AiryAi(-2.5)` | `special.airy(-2.5)[0]` | `AiryFunction.Ai(-2.5)` |
| the derivative of Bi | `SpecialFunctions.AiryBiPrime(-2.5)` | `special.airy(-2.5)[3]` | `AiryFunction.BiDerivative(-2.5)` |
| Riemann's zeta function | None | `special.zeta(1.5)` | `ZetaFunction.Riemann(1.5)` |
| Dawson's integral | None | `special.dawsn(2.5)` | `ErrorFunction.Dawson(2.5)` |
| Fresnel integral C. SciPy gives S and then C | None | `special.fresnel(2.5)[1]` | `TrigonometricIntegral.FresnelC(2.5)` |

## Roots, lowest points and signals

| To do | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| where f is 0 | `FindRoots.OfFunction(f, 1, 2)` | `optimize.brentq(f, 1, 2)` | `Root.Between(f, 1, 2)` |
| roots of 6 - 5x + x^2 | `FindRoots.Polynomial([6, -5, 1])` | `np.roots([1, -5, 6])` | `new Polynomial(6, -5, 1).ComplexRoots()` |
| lowest point, one input | `FindMinimum.OfScalarFunctionConstrained(f, 0, 3)` | `optimize.minimize_scalar(f, bounds=(0, 3)).x` | `Minimum.Between(f, 0, 3).Position` |
| lowest point, several inputs | `FindMinimum.OfFunction(cost, start)` | `optimize.minimize(cost, start, method="Nelder-Mead").x` | `new NelderMead<double>(0.5, 1e-6, 1000).Minimize(cost, start).Position` |
| lowest point within limits | `FindMinimum.OfFunctionConstrained(cost, lower, upper, start)` | `optimize.minimize(cost, start, bounds=optimize.Bounds(lower, upper)).x` | `new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(cost, start, lower, upper).Position` |
| lowest of many valleys, in a box | None | `optimize.differential_evolution(cost, optimize.Bounds(lower, upper)).x` | `new DifferentialEvolution(1e-6, 1000).Minimize(cost, lower, upper, new Random(1)).Position` |
| linear programming, here the most 3x + 5y | None | `optimize.linprog([-3, -5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18]).x` | `LinearProgram.Maximize([3, 5], [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18)], lower: [0, 0]).Position` |
| the same, in whole numbers | None | `optimize.milp([-3, -5], integrality=[1, 1], constraints=optimize.LinearConstraint([[1, 0], [0, 2], [3, 2]], ub=[4, 12, 18])).x` | `IntegerProgram.Maximize([3, 5], [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18)], lower: [0, 0]).Position` |
| quadratic programming, here the least x . a . x / 2 - b . x with a sum of at most 0.5 | None | `optimize.minimize(lambda x: x @ a @ x / 2 - b @ x, [0, 0], bounds=[(0, None)] * 2, constraints={"type": "ineq", "fun": lambda x: 0.5 - x.sum()}).x` | `QuadraticProgram.Minimize(a, -b, [AtMost([1, 1], 0.5)], lower: [0, 0]).Position` |
| Fourier transform | `Fourier.Forward(signal, FourierOptions.Matlab)` | `np.fft.fft(signal)` | `FourierTransform.Forward(signal)` |
| Fourier transform of an image or a map | `Fourier.Forward2D(samples, rows, columns, FourierOptions.Matlab)`, which throws in this package alone | `np.fft.fft2(grid)` | `FourierTransform.Forward(grid)` |
| cosine transform, type 2 | None | `scipy.fft.dct(values) / 2` | `CosineTransform.Forward(values)` |
| sine transform, type 1 | None | `scipy.fft.dst(values, type=1) / 2` | `SineTransform.Forward(values)` |
| convolution | `Polynomial.Multiply(new Polynomial(first), new Polynomial(second)).Coefficients` | `np.convolve(first, second)` | `Convolution.Of(first, second)` |
| waves below 40 hertz, at 1,000 samples a second | None in this package, but in MathNet.Filtering | `scipy.ndimage.convolve1d(samples, scipy.signal.firwin(163, 40, fs=1000, window="hann"), mode="mirror")` | `Filter.LowPass(samples, 1000, 40)` |
| the same with a Butterworth filter of order 4, forwards and backwards | None in this package | `scipy.signal.sosfiltfilt(scipy.signal.butter(4, 40, fs=1000, output="sos"), samples, padlen=len(samples) - 1)` | `Butterworth.LowPass(4, 1000, 40).FilterBothWays(samples)` |
| Savitzky-Golay smoothing, with parabolas over 11 samples | None | `scipy.signal.savgol_filter(samples, 11, 2)` | `SavitzkyGolay.Smooth(samples, 11)` |

A forecast with a season, `ExponentialSmoothing(sales, trend="add", seasonal="add", seasonal_periods=12).fit().forecast(12)` in statsmodels, is `ExponentialSmoothing.Fit(sales, period: 12, trend: true)`. As there, a fit has no trend unless you ask for one. `ets` in R chooses by itself. Here, fit with a trend and without, and keep the fit with the lower `Aicc()`, if there are at least three years of months or four of quarters. `Predict(12)` is the 12th value alone, and not the next 12. With few years, the interval is wider than the usual formula gives, because it also allows for the start of the level and the season, which had to be estimated. A season that multiplies needs logarithms, and there is no damped trend.

A Kalman filter is `KalmanFilter`, which filterpy has too. Its `F` and `Q` go into `Predict(transition, noise)`, its `H` and `R` into `Update(reading, observation, noise)`, and `x` and `P` are `Mean` and `Covariance`. Each call takes its own matrices, so nothing is kept from the last one. In place of `rts_smoother`, make the same calls on a `KalmanSmoother`, and then `Smooth()`. For an `ExtendedKalmanFilter`, pass functions written with `Dual` in place of `F` and `H`, and their Jacobians are worked out. There is no `B` and `u` for a known push: add a state that is always 1, with a variance of 0, and put the push in its column of `transition`. `UnobservedComponents` in statsmodels also finds the variances. Here, search for the highest `LogLikelihood`, with `NelderMead`.

There is no array with NumPy's broadcasting either. Use `Vector`, `Matrix`, or LINQ on an array.

For few, costly tries, as with `gp_minimize` in scikit-optimize, there is a package of its own, Covary.BayesianOptimization. It does not call your function: `Suggest` gives one try at a time, and `Observe` takes its score.

## What differs without an error

These run on both sides, and most give other numbers. Where Covary throws, the others may return a number or NaN. The data:

```csharp
using Covary.Numerics.LinearAlgebra;

var a = Matrix<double>.From([[4, 1], [1, 3]]);
var tall = Matrix<double>.From([[1, 1], [1, 2], [1, 3]]);
var singular = Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
Vector<double> b = [1, 2, 4];
Vector<System.Numerics.Complex> signal = [1, 2, 3, 4];
var table = Matrix<int>.From([[10, 20], [30, 25]]);
double[] x = [1, 2, 3, 4, 5];
double[] y = [3.7, 2.1, 1.5, 0.8, 0.6];
double[] values = [3, 1, 4, 1, 5, 9, 2, 6];
double[] first = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] second = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];
double[] withNaN = [1, 2, double.NaN];
bool[] answers = [false, true, false, true, true];
int[] counts = [1, 0, 3, 2, 5];
```

| What | Math.NET | NumPy, SciPy | Covary |
| --- | --- | --- | --- |
| A gamma or an exponential takes a rate here. SciPy takes a shift and then a scale, which is 1 / rate | `Exponential.CDF(2, 1)` is 0.86 | `stats.expon.cdf(1, scale=2)` is 0.39 | `new Exponential(2).CumulativeProbability(1)` is 0.86 |
| `*` multiplies arrays entry by entry in NumPy | `a * a` is [[17, 7], [7, 10]] | `a * a` is [[16, 1], [1, 9]] | `a * a` is [[17, 7], [7, 10]] |
| NumPy divides a variance by n, and Math.NET by n - 1. Covary has `SampleStandardDeviation` and `PopulationStandardDeviation` | `values.StandardDeviation()` is 2.75 | `np.std(values)` is 2.57 | `values.SampleStandardDeviation()` is 2.75 |
| Quantiles. The default of Math.NET is type R8, and that of NumPy and Covary R7 | `values.Quantile(0.9)` is 8.50 | `np.quantile(values, 0.9)` is 6.90 | `values.Quantile(0.9)` is 6.90 |
| Fourier transforms. Math.NET writes the answer into `signal`, and by default divides by root(n) both ways. `FourierOptions.Matlab` scales as NumPy does | `Fourier.Forward(signal)` is 5, -1 + i, -1, -1 - i | `np.fft.fft(signal)` is 10, -2 + 2i, -2, -2 - 2i | `FourierTransform.Forward(signal)` is 10, -2 + 2i, -2, -2 - 2i |
| Cosine and sine transforms. SciPy doubles each entry, and its `dst` is type 2 unless you pass `type=1`. With `norm="ortho"`, `dct` divides entry 0 here by root(n) and the others by root(n / 2) | None | `scipy.fft.dct([1, 2, 3, 4])` is 20, -6.31, 0, -0.45 | `CosineTransform.Forward([1, 2, 3, 4])` is 10, -3.15, 0, -0.22 |
| A t-test in SciPy assumes equal variances by default, as `PooledT` does | None | `stats.ttest_ind(first, second).pvalue` is 0.0126 | `HypothesisTest.WelchT(first, second).PValue` is 0.0157 |
| SciPy applies Yates's correction to a 2 by 2 table | None | `stats.chi2_contingency(table).pvalue` is 0.100 | `HypothesisTest.ChiSquaredIndependence(table).PValue` is 0.061 |
| scikit-learn has a penalty in logistic regression, which pulls the slopes towards 0, unless you pass `C=np.inf` | None | `LogisticRegression().fit(np.c_[x], answers).coef_[0, 0]` is 0.63 | `LogisticRegression.Fit(x, answers).Slopes[0]` is 1.09 |
| The same for counts, unless you pass `alpha=0` | None | `PoissonRegressor().fit(np.c_[x], counts).coef_[0]` is 0.39 | `PoissonRegression.Fit(x, counts).Slopes[0]` is 0.50 |
| So it also gives a slope where x separates yes from no, and none is the most likely | None | `LogisticRegression().fit([[1], [2], [3], [4]], [0, 0, 1, 1]).coef_[0, 0]` is 0.96 | `LogisticRegression.Fit([1, 2, 3, 4], [false, false, true, true])` throws |
| A normal or log-normal fitted by Math.NET divides by n - 1 | `Normal.Estimate(values).StdDev` is 2.75 | `stats.norm.fit(values)[1]` is 2.57 | `Normal.Fit(values).StandardDeviation` is 2.57 |
| SciPy also fits a shift to a gamma, Weibull, log-normal, exponential, Pareto or beta, unless you pass `floc=0`. A beta needs `fscale=1` too | `Weibull.Estimate(first).Shape` is 7.26 | `stats.weibull_min.fit(first)[0]` is 3.76 | `Weibull.Fit(first).Shape` is 7.26 |
| An inverse Gaussian takes the mean and the shape here. SciPy takes mean / shape, and then the shape as its scale: `invgauss(2 / 3, scale=3)` for these two | `InverseGaussian.CDF(2, 3, 1.5)` is 0.496 | `stats.invgauss.cdf(1.5, 2)` is 0.627 | `new InverseGaussian(mean: 2, shape: 3).CumulativeProbability(1.5)` is 0.496 |
| A Pareto takes the scale first in Math.NET | `Pareto.CDF(1, 3, 2)` is 0.875 | `stats.pareto.cdf(2, 3, scale=1)` is 0.875 | `new Pareto(shape: 3, min: 1).CumulativeProbability(2)` is 0.875 |
| The shape of a generalised extreme value distribution has the other sign in SciPy. That of `genpareto` has the same | None | `stats.genextreme.ppf(0.99, 0.5)` is 1.80 | `new GeneralizedExtremeValue(0, 1, 0.5).Quantile(0.99)` is 17.95 |
| A die. The upper end is left out in SciPy | `DiscreteUniform.PMF(1, 6, 6)` is 0.17 | `stats.randint.pmf(6, 1, 6)` is 0.00 | `new DiscreteUniform(1, 6).Probability(6)` is 0.17 |
| The ends of a cubic spline. `CubicSpline.Natural` is that of Math.NET | `Interpolate.CubicSpline(x, y).Interpolate(1.5)` is 2.79 | `interpolate.CubicSpline(x, y)(1.5)` is 2.68 | `CubicSpline.Through(x, y).At(1.5)` is 2.68 |
| SciPy allows an error of about 0.1% of y in each step unless you pass `rtol`, and the errors add up | `RungeKutta.FourthOrder(1, 0, 2, 1000, (t, y) => -y)[^1]` is 0.1353 | `integrate.solve_ivp(lambda t, y: -y, (0, 2), [1]).y[0, -1]` is 0.1355 | `DifferentialEquation.SolveAdaptively((t, y) => -y, 1, (0, 2), 1e-9).Values[^1]` is 0.1353 |
| Beyond the last point | `Interpolate.Linear(x, y).Interpolate(9)` is -0.20 | `np.interp(9, x, y)` is 0.60 | `LinearInterpolation.Through(x, y).At(9)` throws |
| Beyond the edge of a grid, SciPy gives the value at the edge | None | `interpolate.RectBivariateSpline([1, 2, 3], [0, 1], tall, kx=2, ky=1).ev(9, 1)[0]` is 3 | `BicubicSpline.Through([1, 2, 3], [0, 1], tall).At(9, 1)` throws |
| Beyond scattered points, SciPy carries the surface on | None | `interpolate.RBFInterpolator([[0, 0], [1, 0], [0, 1], [1, 1]], [0, 0, 0, 1])([[2, 2]])[0]` is 2.10 | `ThinPlateSpline.Through(Matrix<double>.From([[0, 0], [1, 0], [0, 1], [1, 1]]), [0, 0, 0, 1]).At(2, 2)` throws |
| In Covary, eigenvalues of a symmetric or Hermitian matrix, also of two matrices, come largest first | `a.Evd().EigenValues` is 2.38, 4.62 | `np.linalg.eigvalsh(a)` is 2.38, 4.62 | `SymmetricEigen<double>.Factorize(a).Values` is 4.62, 2.38 |
| In Covary, right singular vectors are the columns, and not the rows | `tall.Svd().VT` | `np.linalg.svd(tall)[2]` | `Svd<double>.Factorize(tall).RightVectors` |
| Coefficients of a polynomial start with the constant in Covary and Math.NET, and with the highest power in `np.roots`. Here 6 - 5x + x^2 | `FindRoots.Polynomial([6, -5, 1])` is 3, 2 | `np.roots([6, -5, 1])` is 0.50, 0.33 | `new Polynomial(6, -5, 1).ComplexRoots()` is 2, 3 |
| Mann-Whitney. SciPy uses a normal curve with ties, or if both groups have more than 8 values. Covary counts exactly up to 10,000 pairs, unless you pass `PValueMethod.Asymptotic` | None | `stats.mannwhitneyu(values, y).pvalue` is 0.124 | `HypothesisTest.MannWhitney(values, y).PValue` is 0.118 |
| Kendall's test with ties. SciPy uses a normal curve, which can give far too little. Covary shuffles, unless you pass `PValueMethod.Asymptotic` | None | `stats.kendalltau([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]).pvalue` is 0.025 | `HypothesisTest.Kendall([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], new Random(1)).PValue` is 0.1 |
| Dividing whole numbers, in C# | `1 / 2` is 0 | `1 / 2` is 0.5 | `1 / 2` is 0 |
| A NaN in the data | `withNaN.Mean()` is NaN | `np.mean(withNaN)` is NaN | `withNaN.Mean()` throws |
| A matrix from a flat array goes by columns in Math.NET | `Matrix<double>.Build.Dense(2, 2, [1, 2, 3, 4])[0, 1]` is 3 | `np.reshape([1, 2, 3, 4], (2, 2))[0, 1]` is 2 | `Matrix<double>.From([[1, 2], [3, 4]])[0, 1]` is 2 |
| Equations without one answer. What NumPy gives is only rounding, and can differ between computers | `singular.Solve(b)` is NaN, infinity, -infinity | `np.linalg.solve(singular, b)` is -4.5e15, 9.0e15, -4.5e15 | `Lu<double>.Factorize(singular).Solve(b)` throws |

- **P-values** of the t-tests and the rank tests of two groups are two-sided, as they are in SciPy by default. There is no `alternative`. For one side of a t-test, `Sign`, `McNemar` or `FisherExact`, use the result's `NullDistribution`, as the remarks of `OneSampleT`, `Sign`, `McNemar` and `FisherExact` show. `MannWhitney`, `WilcoxonSignedRank` and `Kendall` have only the two-sided p-value.
- **Errors of points**. Only their ratios count, as with `sigma` in `curve_fit`. There is no `absolute_sigma=True`: divide `StandardErrorOfSlope`, or `StandardErrorOfParameter`, by `ResidualStandardDeviation` for the same number. A `sigma` that is a covariance matrix has no counterpart.
- **Readings in groups.** `MixedEffectsRegression.Fit(x, y, groups, varyingSlopes: [])` is the model of `lmer(y ~ x + (1 | g))` in R, of `MixedLM(y, sm.add_constant(x), g)` in statsmodels, and of `fitlme(t, 'y ~ x + (1 | g)')` in MATLAB. These three calls are from their manuals, and were not run. With `[0]` it is that of `(x | g)`. It uses REML, the default of the first two. For MATLAB, that is `'FitMethod', 'REML'`. The intervals and p-values count groups and not readings, so with few groups they are wider than those of lmerTest, and of statsmodels, which uses a normal curve. lme4 gives none. There is one kind of group, so `(1 | school) + (1 | teacher)` has no counterpart.
- **Bayesian regression.** `BayesianRidge` in scikit-learn is something else: it takes no prior for a slope, and finds one width for all of them from the data. `BayesianLinearRegression` takes yours. In R, `stan_glm(y ~ x, prior = normal(2, 1))` of rstanarm has the same prior for the slope, and others for the noise and the intercept, so with few points the numbers differ a little.
- **Differential equations** take a slope of (t, y), as `solve_ivp` does, and `odeint` has y first. `(y, t) => -y` compiles here too, and solves y' = -t.
- **Linear programming** in SciPy keeps every input at 0 or above unless you say otherwise. Here you always write `lower`, and `[]` means no limit. `AtMost` needs `using static Covary.Numerics.Optimization.LinearConstraint;`.
- **Optimisers** do not throw when they stop early. Check `Reason`, as you would check `success` in SciPy. `NonlinearRegression.Fit` does throw if it does not converge.
- **Random numbers** come from the `Random` that you pass in. The same seed gives other draws in each library. Only `PhiloxRandom` has a twin: with `np.random.Philox(key=1)`, `random()`, `integers(0, n)` for an n above 2^32, and the first `bytes(n)` give the same numbers. `Next(100)` and normal draws are others.
- **Sampling** any density: `Metropolis.Sample` takes its log, as `MetropolisSampler` in Math.NET does. It runs four chains and finds the size of a step by itself, and `Draws` throws where the chains have not settled. For NUTS, see [PyMC and Stan](#bayesian-models-from-pymc-or-stan).
- **Slices** such as `values[..2]` are copies, also of a `Vector`. In NumPy, a change to `values[:2]` changes `values`.
- **Gaussian processes** are in the package Covary.GaussianProcesses. `fit` in scikit-learn searches for better settings of the kernel, unless you pass `optimizer=None`. `Fit` here keeps yours, and `GaussianProcessTrainer` searches, also for the noise. `noiseVariance` is `alpha`, or the `noise_level` of a `WhiteKernel`. If `alpha` is an array, pass `standardErrors` to `Fit`: they are deviations and `alpha` holds variances, as the fixed noise of GPyTorch does, so take the root. Training then also looks for noise on top. With a `WhiteKernel`, `predict` adds the noise, as `PredictObservation` does. Nothing scales y as `normalize_y` does: pass a `ConstantMean`, and variances in the units of y squared.
- **Kernels** have their variance inside, so `v * RBF(l)` in scikit-learn is `Rbf(l, v)`. `Matern` with `nu` at 0.5, 1.5 or 2.5 is `Matern12`, `Matern32` or `Matern52`. `b * DotProduct(s)` is `Linear(b, b * s * s, center: 0)`, for one input. There is no polynomial kernel: `DotProduct(s)**2` is `Linear(1, s * s, center: 0)` times itself.

## Bayesian models, from PyMC or Stan

There is no language for models. You write the log density as a function, up to a constant, and `Nuts` draws from it. The calls of PyMC and Stan (CmdStanPy) are from their documentation, and were not run.

| To do | PyMC | Stan | Covary |
| --- | --- | --- | --- |
| describe the model | `with pm.Model():` and its variables | `target += ...`, or `y ~ normal(mean, spread)` | a function of a `VariableVector` that returns the log density |
| a spread above 0 | `pm.HalfNormal("spread", 10)` | `real<lower=0> spread;` | `lower: [0]`, and its prior in the log density |
| draw | `pm.sample(1000, tune=1000)` | `model.sample(iter_sampling=1000)` | `Nuts.Sample(p => Gradient.ByReverseMode(LogDensity, p), initial, initialSpread, new Random(1))` |
| a table of the unknowns | `az.summary(draws)` | `fit.summary()` | `draws.ToString()` |
| the draws of one unknown | `draws.posterior["spread"]` | `fit.stan_variable("spread")` | `draws.Values(p => p[0])` |
| shorter steps | `target_accept=0.99` | `adapt_delta=0.99` | `targetAcceptance: 0.99` |

What differs without an error:

- **A limit** adds the log of its derivative by itself, as in Stan. So do not add it to the log density.
- **Divergences** are a warning there, and the numbers are given. Here `Mean`, `Quantile` and `Probability` throw. `Values` still gives the draws.
- **`targetAcceptance`** is 0.95 unless you say otherwise, and theirs is 0.8. The shorter steps take longer, and diverge less often.
- **`initialSpread`** says how far apart the chains start. Stan starts between -2 and 2, whatever the units, once limits are removed.
- **The covariance** of the unknowns is learnt whole, as with `metric="dense_e"` in Stan, and not only the variances.

## Least squares with complex numbers

`Qr`, `Cholesky` and `Svd` take real matrices only. But (B + i * C) * (x + i * y) = (B * x - C * y) + i * (C * x + B * y), so the real matrix [B, -C; C, B] of twice the size does the same to x and y, one above the other. For a complex matrix `a` and a vector `b`:

```csharp
var (m, n) = (a.Rows, a.Columns);
var real = Matrix<double>.Create(2 * m, 2 * n, (i, j) =>
{
    var entry = a[i % m, j % n];
    return i < m == j < n ? entry.Real : i < m ? -entry.Imaginary : entry.Imaginary;
});
var parts = Vector<double>.Create(2 * m, i => i < m ? b[i].Real : b[i - m].Imaginary);

var xy = Qr<double>.Factorize(real).SolveClosest(parts);
var x = Vector<Complex>.Create(n, i => new Complex(xy[i], xy[i + n]));
```

`Svd<double>.Factorize(real).Values` has each singular value of `a` twice, so take every other one. Do not take the singular vectors from it: if `a` itself has a value twice, every other vector can be the same one again.
