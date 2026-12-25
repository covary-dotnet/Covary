using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Programs that random search found, as each was wrong or refused at some time. Most are what is left of a larger one.
/// </summary>
public class QuadraticFoundTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_ForProgramsThatWereRefusedOrWrong_FindsTheLowest()
    {
        (string What, QuadraticCase Program)[] found =
        [
            ("An input that is only pushed by the price of another", new(
                [
                    [0, 0], [0, 9]
                ],
                [-1, 1],
                [
                    new Row([0.00006103515625, -3], -Infinity, 0)
                ],
                [0, 0], [Infinity, Infinity])),
            ("All in the last of seven kinds of cash and shares, which pays just enough", new(
                [
                    [0.0001, 0, 0, 0, 0, 0, 0], [0, 0.0001, 0, 0, 0, 0, 0],
                    [0, 0, 0.0005000000000000001, 0.0004000000000000001, 0, 0, 0],
                    [0, 0, 0.0004000000000000001, 0.0005000000000000001, 0, 0, 0],
                    [0, 0, 0, 0, 0.0001, 0, 0], [0, 0, 0, 0, 0, 0.0001, 0], [0, 0, 0, 0, 0, 0, 1e-20]
                ],
                [0, 0, 0, 0, 0, 0, 0],
                [
                    new Row([1, 1, 1, 1, 1, 1, 1], 1000, 1000),
                    new Row([0.001, 0.001, 0.092, 0.093, 0.001, 0.001, 0.106], 106, Infinity)
                ],
                [0, 0, 0, 0, 0, 0, 0], [1000, 1000, 1000, 1000, 1000, 1000, 1000])),
            ("Cash that is a millionth of the other unit, and all that is allowed", new(
                [
                    [1e-34, 0], [0, 0.0001]
                ],
                [0, 0],
                [
                    new Row([1e-6, 1], 1, 1),
                    new Row([0, -0.01], 0, Infinity)
                ],
                [0, 0], [1000000, 2])),
            ("An input of 0 that comes out as 1e-16", new(
                [
                    [0.1, 0, 0, 0, 0, 0, -0.1, 0], [0, 0.9, 0.6, 0, 0, 0, 0, -0.6],
                    [0, 0.6, 2.2, 0.6, -0.3, 0, 0, -0.4], [0, 0, 0.6, 0.4, -0.2, 0, 0, 0],
                    [0, 0, -0.3, -0.2, 0.1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
                    [-0.1, 0, 0, 0, 0, 0, 0.1, 0], [0, -0.6, -0.4, 0, 0, 0, 0, 0.4]
                ],
                [-0.1, -0.6, 6.8, 2.4, -1.2, 0.2, 0, 0.4],
                [
                    new Row([0, 0, -0.3, 0, -0.3, 0, 0.1, 0.4], -0.09, -0.03)
                ],
                [-3, -3, -0.7, -0.1, 0, 0.3, -0.8, -3.5], [0, 3, 0.3, 0.5, 3, 0.4, 0.4, 2.5])),
            ("Cash of 1e12 in a unit of 1e-8 of the other", new(
                [
                    [1.0000000000000001e-44, 0],
                    [0, 0.004843976042118751]
                ],
                [0, 0],
                [
                    new Row([1e-08, 0.03280839895013123],
                        10000, 10000),
                    new Row([0, -32.808398950131235],
                        0, Infinity)
                ],
                [-500000000000, -152400],
                [2000000000000, 304800])),
            ("Cash that pays for all but the last digits of the rest", new(
                [
                    [1.0000000000000001e-34, 0, 0, 0, 0, 0],
                    [0, 0.0909, -0.02, -0.027999999999999997, -0.03, -0.02],
                    [0, -0.02, 0.1059, 0.055999999999999994, 0.06, 0.04],
                    [0, -0.027999999999999997, 0.055999999999999994, 0.07979999999999998,
                        0.08399999999999999, 0.055999999999999994],
                    [0, -0.03, 0.06, 0.08399999999999999, 0.11399999999999999, 0.06],
                    [0, -0.02, 0.04, 0.055999999999999994, 0.06, 0.11530000000000001]
                ],
                [0, 0, 0, 0, 0, 0],
                [
                    new Row([1, 1, 1, 1, 1, 1],
                        250, 250),
                    new Row([0.06, 0, 0.12, 0.03, -0.01, 0.01],
                        12.499999999999998, Infinity)
                ],
                [-125, -125, -125, -125, -125, -125],
                [250, 250, 250, 250, 500, 500])),
            ("A debt of cash beside a machine in other units", new(
                [
                    [1e-34, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 1.5500031000062e-22, 0, 0, 0],
                    [0, 0, 0, 1181760000.0000002, 20095144.356955383, 366.7333333333334],
                    [0, 0, 0, 20095144.35695538, 1238979.9085153725, 10.83588509769612],
                    [0, 0, 0, 366.73333333333335, 10.83588509769612, 0.0013656913580246913]
                ],
                [0.4, 0, 0, -50000, 0, 0],
                [
                    new Row([0.1, 10000, 39.37007874015748, 10000, 328.0839895013123, 0.027777777777777776],
                        100000, 100000),
                    new Row([0, 0, 0, 2.54, 0.25, 5.644444444444445e-05],
                        2.54e-07, Infinity)
                ],
                [-500000, -5, -1270, -5, -152.4, -1800000],
                [2000000, 20, 2540, 10, 609.6, 7200000])),
            ("Typed squares of rank 1, and two inputs without any", new(
                [
                    [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 2e-8, 5.54e-6, 1.022e-5],
                    [0, 0, 5.54e-6, 0.0015345799999999998, 0.0028309399999999997],
                    [0, 0, 1.022e-5, 0.0028309399999999997, 0.00522242]
                ],
                [0, 0, -2.2e-7, -6.094e-5, -0.00011242000000000001],
                [
                    new Row([1, 1, 1, 1, 1], 1, 1)
                ],
                [0, 0, 0, 0, 0], [1, 1, 1, 1, 1])),
            ("A constraint three times, once with other last digits", new(
                [
                    [1.5625, 0, -0.9375, 0], [0, 0, 0, 0], [-0.9375, 0, 0.5625, 0], [0, 0, 0, 0]
                ],
                [1.1175870895385742e-8, 3.725290298461914e-9, -1.1175870895385742e-8, -3.725290298461914e-9],
                [
                    new Row([0.375, 0.125, -0.375, -0.125], -2, Infinity),
                    new Row([0.375, 0.125, -0.375, -0.125], -2, Infinity),
                    new Row([0.3749999990686774, 0.125, -0.3749999995343387, -0.12500000093132257],
                        -2.000000001862645, Infinity)
                ],
                [0, 0, 0, 0], [256, 256, 256, 256])),
            ("Prices of 7e7 that cancel", new(
                [
                    [8, -15, 0, 0, 0], [-15, 28.125, 0, 0, 0], [0, 0, 14.0625, 0, 0], [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]
                ],
                [-1, 0, -1, 0, 0],
                [
                    new Row([0, 0, -0.25, 0, 0.25], 0, Infinity),
                    new Row([2.9802322387695312e-8, 0, -0.4999999701976776, 0, 0.5], 0.000457763671875,
                        0.000457763671875)
                ],
                [0, 0, 0, 0, 0], [65536, 65536, 65536, 65536, 65536])),
            ("A limit of 0 where another one is met", new(
                [
                    [0, 0, 0, 0], [0, 6, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]
                ],
                [0, 4.76837158203125e-7, 0, -9.5367431640625e-7],
                [
                    new Row([0, 0, 0, -0.125], -Infinity, 0),
                    new Row([0, 9.5367431640625e-7, 0, -0.2500019073486328], 0, Infinity)
                ],
                [-Infinity, -Infinity, 0, 0], [Infinity, Infinity, 0, 16])),
            ("Prices of 1e14, as the two pay nearly the same", new(
                Diagonal(0, 0, 0, 77243076000000),
                [7.086614173228345, 0, 0.00144, 0],
                [
                    new Row([328.0839895013123, 1, 0.1, 100000000], 100000000000, 100000000000),
                    new Row([9.84251968503937, 0.03, 0.003, 4200000], 4200000000, Infinity)
                ],
                [-152400000, -50000000000, -500000000000, -500], [304800000, 100000000000, 1000000000000, 1000])),
            ("An input of 1e-9 beside a square of 1e17", new(
                [
                    [19, -3.0517578125e-5, -1, -1744830464],
                    [-3.0517578125e-5, 1.1641532182693481e-10, 7.62939453125e-6, 3072],
                    [-1, 7.62939453125e-6, 1, 134217728], [-1744830464, 3072, 134217728, 1.6212958658533786e17]
                ],
                [-306.5, 0.0004901885986328125, 16, 28051505152],
                [],
                [16, 0, 0, 0], [16.25, 2097152, 16, 1.1920928955078125e-7])),
            ("The same, with inputs that have no limits", new(
                [
                    [5.0440315826549555e17, -5905580032, -805306368, 360448], [-5905580032, 112, 48, -0.001953125],
                    [-805306368, 48, 36, 0.00146484375], [360448, -0.001953125, 0.00146484375, 3.8743019104003906e-7]
                ],
                [268435456, 0, 0, 0.015625],
                [],
                [0, -Infinity, 0, -Infinity], [3.725290298461914e-8, Infinity, Infinity, Infinity])),
            ("Six inputs that depend on each other", new(
                [
                    [0.000229, -0.00018700000000000002, 0.067, -0.0647, 0.0632, -0.0229],
                    [-0.00018700000000000002, 0.0007570000000000001, -0.127, 0.0785, -0.0776, 0.0187],
                    [0.067, -0.127, 28.25, -22, 21.6, -6.7],
                    [-0.0647, 0.0785, -22, 19.369999999999997, -18.96, 6.47],
                    [0.0632, -0.0776, 21.6, -18.96, 18.560000000000002, -6.32],
                    [-0.0229, 0.0187, -6.7, 6.47, -6.32, 2.29]
                ],
                [-0.01, -0.01, -1, -1, -1, -1],
                [
                    new Row([0.01, -0.01, 1, -1, 1, -1], 0, 0)
                ],
                [0, 0, 0, 0, 0, 0], [10, 10, 0.1, 0.1, 0.1, 0.1])),
            ("Four limits beside a flat square", new(
                [
                    [0.0625, -0.3125, 0, 0], [-0.3125, 1.5625, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
                ],
                [-6.103515625e-5, 0, 0, 6.103515625e-5],
                [
                    new Row([0.5, 0.25, 0.125, 0.5], -Infinity, 1952), new Row([0, 1, 0.875, 0.375], 1824, Infinity),
                    new Row([-0.375, 0.25, -0.75, 0.875], -2016, Infinity)
                ],
                [0, 0, 0, 0], [1280, 16384, 16384, 16384])),
            ("Cash of three kinds, in other units", new(
                [
                    [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 4516.360282720565, 681912992.1259842, 8.23799212598425],
                    [0, 0, 0, 681912992.1259842, 519987203999999.94, 2400102.0000000005],
                    [0, 0, 0, 8.23799212598425, 2400102, 0.047007]
                ],
                [0, 0.2834645669291339, 0, 10.629921259842519, -720000.0000000001, 0],
                [
                    new Row([60, 1417.3228346456692, 11811.023622047243, 11811.023622047243, 3600000000, 60],
                        3600000000, 3600000000),
                    new Row([0.1, 2.3622047244094486, 19.68503937007874, 0, 2000000, 0.15], 6000000, Infinity)
                ],
                [0, 0, 0, 0, 0, 0], [120000000, 2540000, 304800, 609600, 2, 120000000])),
            ("A little of a fifth asset beside cash", new(
                [
                    [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0],
                    [0, 0, 7367100000000, 1433100000000, 2636100.0000000005, 480819000.00000006],
                    [0, 0, 1433100000000, 4419700000000, 588300.0000000002, 126089000.00000001],
                    [0, 0, 2636100.0000000005, 588300.0000000002, 5.1115, 216.819],
                    [0, 0, 480819000.0000001, 126089000, 216.819, 55495.21]
                ],
                [0, 800, 0, 0, 0, 0],
                [
                    new Row([3280.839895013123, 10000000, 1000000000, 1000000000, 1000, 100000], 1000000000000,
                        1000000000000),
                    new Row([944.8818897637794, 2880000, 72000000, 108000000, 324, 18000], 288000000000, Infinity)
                ],
                [0, 0, 0, 0, 0, 0], [609600000, 100000, 2000, 2000, 1000000000, 10000000])),
            ("An input of 1e-18 beside 1e9", new(
                [
                    [0, 0, 0, 0, 0], [0, 9.999999999999999e-28, 0, 0, 0], [0, 0, 1.0000000000000001e-20, 0, 0],
                    [0, 0, 0, 14.2484, 31210], [0, 0, 0, 31210, 713010000.0000001]
                ],
                [0.06999999999999999, 0, 0, -0.0009, 0],
                [
                    new Row([1000000, 0.1, 10000, 10000, 100000000], 100000000000, 100000000000),
                    new Row([1440000, 0.144, 14400, 0, 144000000], 144000000000, Infinity)
                ],
                [0, 0, 0, 0, 0], [100000, 2000000000000, 10000000, 20000000, 1000])),
            ("Impossible by a last digit, with assets that pay the same", new(
                Diagonal(0, 0, 2.31775e-8),
                [0.0001016, 0, -5.644444444444445e-7],
                [
                    new Row([1000000, 277.77777777777777, 277.77777777777777], 73211550000, 73211550000),
                    new Row([0.07, 1.9444444444444445e-5, -2.777777777777778e-6], 5124.808500000001, Infinity)
                ],
                [0, 0, 0], [73211.55, 527123160, 527123160])),
            ("The same with a variance of 1e-23", new(
                Diagonal(9.999999999999999e-16, 1.0763910416709721e-23, 0, 5.447721e-16),
                [0, 0, 0, -9e-12],
                [
                    new Row([10000, 3.280839895013123, 0.0002777777777777778, 1e-6], 1000000000, 1000000000),
                    new Row([35999.99999999999, 11.811023622047243, 0.0009999999999999998, 2.4e-6], 3600000000,
                        Infinity)
                ],
                [0, 0, 0, 0], [100000, 304800000, 3600000000000, 2000000000000000])),
            ("The same with five assets", new(
                [
                    [7.716049382716049e-20, 0, 0, 0, 0], [0, 1e-33, 0, 0, 0], [0, 0, 1.5500031000062e-30, 0, 0],
                    [0, 0, 0, 7.4736e-12, 1.6346456692913387e-9],
                    [0, 0, 0, 1.6346456692913385e-9, 2.3073966147932298e-6]
                ],
                [0, 0, 0, -6e-11, 0],
                [
                    new Row([8.466666666666667e-5, 0.00030480000000000004, 0.12000000000000001,
                        0.00030480000000000004, 0.12000000000000001], 304800000, 304800000),
                    new Row([22.22222222222222, 80, 31496.062992125982, -10, 15748.031496062991], 80000000000000,
                        Infinity)
                ],
                [0, 0, 0, 0, 0], [7200000000000, 2000000000000, 5080000000, 1000000000000, 2540000000])),
            ("Flows round a ring of six", new(
                Diagonal(0, 0, 0, 0, 0, 0),
                [0, 0, 0, 5, 0, 0],
                [
                    new Row([1, 0, 0, 0, 0, -1], -0.3, -0.3), new Row([-1, 0.01, 0, 0, 0, 0], 0.2, 0.2),
                    new Row([0, -36, 3600, 0, 0, 0], 0, 0), new Row([0, 0, -1, 1, 0, 0], 0.1, 0.1),
                    new Row([0, 0, 0, -1, 1, 0], 0, 0), new Row([0, 0, 0, 0, -1, 1], 0, 0)
                ],
                [0, 0, 0, 0, 0, 0], [Infinity, Infinity, Infinity, Infinity, Infinity, Infinity])),
            ("Flows round a ring of seven", new(
                Diagonal(0, 0, 0, 0, 0, 0, 0),
                [0, 0, 0, 3, 0, 0, 0],
                [
                    new Row([2.54, 0, 0, 0, 0, -2.54, 0.0254], -0.762, -0.762),
                    new Row([-1, 1, 0, 0, 0, 0, -0.01], 0.3, 0.3), new Row([0, -1, 1, 0, 0, 0, 0], 0, 0),
                    new Row([0, 0, -1, 1, 0, 0, 0], 0, 0), new Row([0, 0, 0, -1, 1, 0, 0], 0, 0),
                    new Row([0, 0, 0, 0, -1, 1, 0], 0, 0)
                ],
                [0, 0, 0, 0, 0, 0, 0], [Infinity, Infinity, Infinity, Infinity, Infinity, Infinity, Infinity]))
        ];

        foreach (var (_, program) in found)
        {
            // with more than six inputs or constraints the conditions have to do
            var near = program.Minimize().Position.ToArray();
            if (program.Inputs + program.Rows.Length > 7)
            {
                QuadraticAssert.Solves(program);
                continue;
            }

            var exact = ExactAnswer.Of(program, near);
            if (exact.Verdict == Verdict.Lowest) QuadraticAssert.Solves(program, exact, compare: false);
            else QuadraticAssert.Solves(program);
        }
    }

    [Fact]
    public void Minimize_WhenAnEqualityIsAnotherInOtherUnits_DoesNotLoseItself()
    {
        // the last equality is a third of the first, and the second is 0.47 or 0.7 times whole tenths. A table that is
        // worked out from all three divides by 0
        QuadraticCase[] same =
        [
            new(
                Diagonal(1, 0, 0),
                [-0.8, 0.7, 0.8],
                [
                    new Row([1.7, 1.2, 1.2], 2.63, 2.63),
                    new Row([0.9400000000000001, 0.23500000000000001, 0.705], 1.457, 1.457),
                    new Row([0.5666666666666667, 0.39999999999999997, 0.39999999999999997], 0.8766666666666666,
                        0.8766666666666666)
                ],
                [0, 0, 0], [10, 10, 10]),
            new(
                Diagonal(0, 0, 0, 0.5),
                [-0.8, 0.1, 0.1, 0.7],
                [
                    new Row([1, 0.4, 1, 0.6], 9.02, 9.02),
                    new Row([0.06666666666666667, -0.03333333333333333, -0.09999999999999999, -0.26666666666666666],
                        -2.283333333333333, -2.283333333333333),
                    new Row([1.175, 0.47000000000000003, 1.175, 0.705], 10.5985, 10.5985)
                ],
                [0, 0, 0, 0], [10, 10, 10, 10]),
            new(
                Diagonal(0, 0.5, 0, 1, 1),
                [0.9, 0.1, -0.5, 0.4, 0.5],
                [
                    new Row([0.6, 0.5, 1.2, 0.8, 0.2], 14.91, 14.91),
                    new Row([0.26666666666666666, 0.4666666666666666, -0.3, -0.19999999999999998,
                        -0.06666666666666667], 2.1666666666666665, 2.1666666666666665),
                    new Row([0.19999999999999998, 0.16666666666666666, 0.39999999999999997, 0.26666666666666666,
                        0.06666666666666667], 4.97, 4.97)
                ],
                [0, 0, 0, 0, 0], [10, 10, 10, 10, 10])
        ];

        foreach (var program in same) QuadraticAssert.Solves(program);
    }

    [Fact]
    public void Minimize_WhenOnlyLastDigitsDecide_RefusesTheseTwo()
    {
        // known limits of the method. Both have a covariance that is flat along some ways, and there H x cancels to its
        // last digits: beside terms of 1e-4 in the first, and in other units in the second
        QuadraticCase[] refused =
        [
            new(
                [
                    [5.209884999999999e-5, 0.00012633345, 8.34815e-5, 1.77699e-5, 4.969749999999999e-5,
                        -6.189659999999999e-5, -6.9118e-5, -2.9418379999999998e-5, 0.00010047499999999999,
                        8.680294999999999e-5],
                    [0.00012633345, 0.00030800005, 0.00019547549999999998, 5.1047299999999995e-5,
                        0.00013912149999999998, -0.000130438, -0.00016186, -5.6856599999999994e-5, 0.000268737,
                        0.00022054954999999998],
                    [8.34815e-5, 0.00019547549999999998, 0.000162985, -4.943999999999992e-6, 1.4749999999999952e-6,
                        -0.000181719, -0.00013487000000000001, -0.00010794669999999998, 5.5599999999999996e-5,
                        9.68305e-5],
                    [1.77699e-5, 5.1047299999999995e-5, -4.943999999999992e-6, 4.428385e-5, 0.0001063475, 7.329385e-5,
                        4.010499999999998e-6, 5.9516805e-5, 0.0001548225, 7.794280000000001e-5],
                    [4.969749999999999e-5, 0.00013912149999999998, 1.4749999999999952e-6, 0.0001063475, 0.00025649,
                        0.0001617545, -1.4149999999999992e-6, 0.00013460485, 0.000377795, 0.0001958515],
                    [-6.189659999999999e-5, -0.000130438, -0.000181719, 7.329385e-5, 0.0001617545, 0.00030670645,
                        0.0001502485, 0.00020673238499999995, 0.00017837849999999999, 1.6256500000000003e-5],
                    [-6.9118e-5, -0.00016186, -0.00013487000000000001, 4.010499999999998e-6, -1.4149999999999992e-6,
                        0.0001502485, 0.000111605, 8.922305e-5, -4.629499999999999e-5, -8.0275e-5],
                    [-2.9418379999999998e-5, -5.6856599999999994e-5, -0.00010794669999999998, 5.9516805e-5,
                        0.00013460485, 0.00020673238499999995, 8.922305e-5, 0.00014316710049999998,
                        0.00016262404999999998, 3.893825e-5],
                    [0.00010047499999999999, 0.000268737, 5.5599999999999996e-5, 0.0001548225, 0.000377795,
                        0.00017837849999999999, -4.629499999999999e-5, 0.00016262404999999998, 0.000573985,
                        0.000319852],
                    [8.680294999999999e-5, 0.00022054954999999998, 9.68305e-5, 7.794280000000001e-5, 0.0001958515,
                        1.6256500000000003e-5, -8.0275e-5, 3.893825e-5, 0.000319852, 0.00020574905]
                ],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [
                    new Row([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 1, 1),
                    new Row([-0.003385, -0.009345, -0.0006500000000000004, -0.006615, -0.016, -0.009465,
                        0.0005500000000000001, -0.008024499999999999, -0.02375, -0.012545], -0.008922949999999999,
                        Infinity)
                ],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            new(
                [
                    [1e-34, 0, 0, 0, 0, 0], [0, 7.7160493827160495e-28, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 7.285511111111112, 262.72965879265087, 46353333.33333334],
                    [0, 0, 0, 262.72965879265087, 1041300.6937124985, 14127296587.92651],
                    [0, 0, 0, 46353333.33333334, 14127296587.926508, 9.0297e16]
                ],
                [0, 0, 0, 5, 0, -700000000],
                [
                    new Row([2.5400000000000002e-6, 0.0007055555555555555, 0.042333333333333334, 0.042333333333333334,
                        8.333333333333332, 2540000], 635, 635),
                    new Row([3e-6, 0.0008333333333333334, 0.05, 0.05999999999999999, 23.622047244094485, 3000000],
                        750, Infinity)
                ],
                [0, 0, 0, 0, 0, 0], [500000000, 1800000, 30000, 30000, 76.2, 0.0005])
        ];

        foreach (var program in refused) AssertRefused(program);
    }

    [Fact]
    public void Minimize_WhenTwoLinesOfAGridAreParallel_LetsNoFlowGoRound()
    {
        // two lines join the same two places, so their flows are multiples of each other but for the last digit. In
        // fractions the answer is (516, 0, 0, 0, 0, 0). A last digit more in one factor, and a flow of 1e20 goes round
        QuadraticAssert.Solves(new(
            Diagonal(0.11180555555555556, 1.85e-5, 0, 0, 0, 0),
            [2083.3333333333335, 34, 0, 0, 0, 0],
            [
                new Row([0, 0, -0.489795918367347, 0.0489795918367347, 0.12, 0], 0, 0),
                new Row([0, 0, 0.594059405940594, -0.0594059405940594, 0, 1.2e-5], 0, 0),
                new Row([300, 0, 0, 0, -36, 0.0036], 154800, 154800), new Row([0, 0.012, 0, 0, 0.12, -1.2e-5], 0, 0)
            ],
            [0, 0, 0, -Infinity, -500000, -5000000000], [12000, 1000000, 0, Infinity, 500000, 5000000000]));
    }

    [Fact]
    public void Minimize_WhenSmallPricesDo_DoesNotGiveHugeOnesThatCancel()
    {
        // constraints that come two or three times, once with other last digits. In the first, prices of 2.1e14 on the
        // first and third are right in fractions, but their last digits are worth 0.004. A price of 3.2e9 on the fifth
        // and one of 0.83 on the third do as well. The third and fourth have been refused in place of that
        QuadraticCase[] programs =
        [
            new(
                Diagonal(0, 1),
                [805306368.0625, -805306368.9375],
                [
                    new Row([0.375, 0.375], 0.1875, Infinity), new Row([0.375, 0.375], 0.1875, Infinity),
                    new Row([-0.375, -0.37500762939453125], -0.1875019073486328, Infinity),
                    new Row([-0.25, 0.25], 0, Infinity), new Row([0.25, -0.25], 0, Infinity),
                    new Row([-0.75, 0.75], -Infinity, 0)
                ],
                [0, 0], [16, 16]),
            new(
                [
                    [9, 3], [3, 1]
                ],
                [-2147483657.8125, -4294967293.75],
                [
                    new Row([-0.125, -1], -0.375, Infinity), new Row([-0.125, -1], -0.375, -0.375),
                    new Row([-0.25, -1.9999998211860657], -0.7499999552965164, Infinity),
                    new Row([-0.125, -0.25], -Infinity, -0.1875), new Row([0.125, 0.25], 0.1875, 0.1875),
                    new Row([-0.25, -0.49999999930150807], -0.374999999825377, Infinity)
                ],
                [0, 0], [16, 16]),
            new(
                Diagonal(0, 0.5625, 0, 0),
                [-1.125, 0.0625, 2.4375, -2.875],
                [
                    new Row([-0.25, 0.125, 0.875, 0.25], 1.5, Infinity),
                    new Row([-0.25, 0.125, 0.875, 0.25], 1.5, 1.5),
                    new Row([-0.5000000149011612, 0.25, 1.7500000298023224, 0.4999999552965164], 2.999999761581421,
                        Infinity)
                ],
                [0, 0, 0, 0], [256, 256, 256, 256]),
            new(
                [
                    [4, -4, -6, 6, -2], [-4, 4, 6, -6, 2], [-6, 6, 9, -9, 3], [6, -6, -9, 9, -3], [-2, 2, 3, -3, 1]
                ],
                [3.5, 3.5, -7.75, -0.25, 4.75],
                [
                    new Row([-0.375, 1, 0.375, -0.875, -0.875], -1, -1),
                    new Row([-0.375, 0.9999999776482582, 0.3750000149011612, -0.875, -0.8750000149011612], -Infinity,
                        -1.0000000074505806),
                    new Row([0.25, -0.125, -0.75, 0.625, -0.5], -0.65625, -0.65625),
                    new Row([0.250244140625, -0.125, -0.75, 0.62548828125, -0.5], -0.65606689453125, Infinity),
                    new Row([0.25, 0.875, -0.5, -0.375, -0.125], -0.40625, -0.40625),
                    new Row([0.25, 0.875, -0.5, -0.3749999972060323, -0.12500000093132257], -Infinity,
                        -0.40625000023283064)
                ],
                [0, 0, 0, 0, 0], [16, 16, 16, 16, 16])
        ];

        foreach (var program in programs) QuadraticAssert.Solves(program);
    }

    [Fact]
    public void Minimize_WhenPricesOfTheExactAnswerAre2E14_FindsAnAnswerWithinTheLastDigits() =>
        QuadraticAssert.Solves(new(
                Diagonal(0, 6e-32, 7.8723e-6),
                [0, 0.054, 0],
                [
                    new Row([0.00254, 2.54, 0.00254], 2.54, 2.54),
                    new Row([2.9999999999999997e-5, 0.03, 1e-5], 0.03, Infinity)
                ],
                [0, 0, 0], [2000, 2, 1000]));

    [Fact]
    public void Minimize_WhenFourteenLimitsMeet_IsRightButForTheLastDigitOfItsPrices()
    {
        // prices of 10923 and -10923 cancel between two constraints that agree to six digits, where 0 would do. So
        // their last digits leave a derivative of 1.5e-13 where 0 is right. The position and the value are not touched
        var program = new QuadraticCase(
            Diagonal(0, 0, 0, 0),
            [0, 2.384185791015625e-7, -1.9073486328125e-6, 0.125],
            [
                new Row([0, 0, 0, 0], 0, Infinity), new Row([0, 0, 0, 0], 0, Infinity),
                new Row([0, -0.125, 0, 0], 0, Infinity), new Row([0, -0.125, 0, 0], -Infinity, 0),
                new Row([0, 0, 0, 0], 0, Infinity), new Row([0, 0, 0, 0], 0, Infinity),
                new Row([0, -0.125, 0, 0.25], 0.0625, Infinity), new Row([0, -0.125, 0, 0.25], 0.0625, Infinity),
                new Row([0, 0, -0.125, -0.375], -0.09375, Infinity),
                new Row([0, 0, -0.12499618530273438, -0.375], -Infinity, -0.09375),
                new Row([0, 0, 0, 0], 0, Infinity), new Row([0, 0, 0, 0], 0, Infinity),
                new Row([0, 0, 0, -0.125], -0.03125, Infinity),
                new Row([0, 4.76837158203125e-7, 0, -0.125], -0.03125, Infinity)
            ],
            [0, -Infinity, -Infinity, -Infinity], [16, Infinity, Infinity, Infinity]);

        var answer = program.Minimize();

        Assert.Equal([0, 0, 0, 0.25], answer.Position.ToArray());
        Assert.Equal(0.03125, answer.Value);
        Assert.InRange(answer.ShadowPrices.ToArray().Max(Math.Abs), 0, 1.1e4);
    }

    [Fact]
    public void Minimize_WhenEqualitiesAreRepeatedInOtherUnits_RefusesNoneOfTwelveHundred()
    {
        // six equalities, where 1, 3 and 5 are the same but for a factor and its last digit, and so are 2, 4 and 6. The
        // amounts are chosen first, so there is an answer to the rounding. In fractions there is often none
        var random = new Random(1);
        for (var trial = 0; trial < 1200; trial++)
        {
            var program = Repeated(random);
            var answer = program.Minimize();
            if (trial % 20 == 0) Assert.Null(OptimalityJudge.FaultOf(program, answer));
        }
    }

    [Fact]
    public void Minimize_WhenACovarianceOfRankTwoAllowsNoRiskAtAll_RefusesNoneOf2500()
    {
        // two days of returns say nothing about a third direction, so some mixes have a risk of exactly 0. There H x is
        // the last digits of terms that cancel. About one in 60,000 of these is refused, and none of the first 2,500
        var random = new Random(1);
        var refused = new List<int>();
        for (var trial = 0; trial < 2500; trial++)
        {
            var program = FromTwoDays(random);
            try
            {
                var answer = program.Minimize();
                if (trial % 250 == 0) Assert.Null(OptimalityJudge.FaultOf(program, answer));
            }
            catch (CalculationException error)
            {
                refused.Add(trial);
                Assert.StartsWith("No answer was found, because rounding", error.Message);
            }
        }

        Assert.Empty(refused);
    }

    [Fact]
    public void Minimize_ForAParabolaThroughYears_FindsTheFit()
    {
        // least squares for a + b * t + c * t^2, with t from 1990 to 2024. The columns are nearly the same, and H bends
        // 3e-11 of its terms along the flattest way. The readings are on 5 + (t - 2000)^2 / 64, so that is the fit
        double[][] columns = [.. Enumerable.Range(1990, 35).Select(year => new[] { 1, year, (double)year * year })];
        double[] readings = [.. columns.Select(row => 5 + (row[1] - 2000) * (row[1] - 2000) / 64)];
        var hessian = Sums((i, j) => columns.Sum(row => 2 * row[i] * row[j]));
        var costs = Enumerable.Range(0, 3).Select(i => -2 * columns.Zip(readings, (row, y) => row[i] *
            y).Sum()).ToArray();

        var fit = QuadraticAssert.Solves(new(hessian, costs, [], All(3, -Infinity), All(3, Infinity))).Position;

        // the last digits of the sums are worth about 1e-16 / 3e-11 of each coefficient
        Assert.Equal(5 + 2000 * 2000 / 64.0, fit[0], 0.5);
        Assert.Equal(-4000 / 64.0, fit[1], 5e-4);
        Assert.Equal(1 / 64.0, fit[2], 1e-7);

        static double[][] Sums(Func<int, int, double> sum) =>
            [.. Enumerable.Range(0, 3).Select(i => Enumerable.Range(0, 3).Select(j => sum(i, j)).ToArray())];
    }

    [Fact]
    public void Minimize_WhenTheLastDigitsOfTheHessianDecide_NeverGivesAnAnswer()
    {
        // the same parabola through eight readings of one year, 1990.0 to 1990.7. Now H bends less than its last digit,
        // and in fractions down. One digit more or less, and the lowest point is at 3e6 instead, or at -1e6
        var program = new QuadraticCase(
            [
                [16, 31845.600000000002, 63383890.8], [31845.600000000002, 63383890.8, 126156130397.56801],
                [63383890.8, 126156130397.56801, 251094864119762.2]
            ],
            [-42.879999999999995, -85345.888, -169867553.66599995], [], All(3, -Infinity), All(3, Infinity));

        var error = Assert.Throws<CalculationException>(() => program.Minimize());
        Assert.StartsWith(
            "The lowest point depends on the rounding of hessian, which is flat to its last digits along " +
            "inputs 0, 1, 2",
            error.Message);
    }

    private static void AssertRefused(QuadraticCase program)
    {
        var error = Assert.Throws<CalculationException>(() => program.Minimize());
        Assert.StartsWith("No answer was found, because rounding became too large", error.Message);
    }

    private static QuadraticCase Repeated(Random random)
    {
        var n = random.Next(3, 6);
        double[] Tenths(int least, int most) =>
            [.. Enumerable.Range(0, n).Select(_ => random.Next(least, most) / 10.0)];
        double[] x = Tenths(0, 100), a = Tenths(1, 20), b = Tenths(-9, 20);
        double Sum(double[] factors) => Math.Round(factors.Zip(x, (factor, at) => factor * at).Sum(), 2);
        var (sumOfA, sumOfB) = (Sum(a), Sum(b));

        Row[] rows = [.. Enumerable.Range(0, 6).Select(k =>
        {
            var unit = k == 0 ? 1 : new[] { 0.7, 1.04, 1 / 3.0, 12, 0.01, 1.175 }[random.Next(6)];
            var (factors, sum) = k % 2 == 0 ? (a, sumOfA) : (b, sumOfB);
            return new Row([.. factors.Select(factor => factor * unit)], sum * unit, sum * unit);
        })];
        double[] squares = [.. Enumerable.Range(0, n).Select(_ => random.Next(0, 3) / 2.0)];
        return new(Diagonal(squares), Tenths(-9, 10), rows, new double[n], All(n, 10));
    }

    private static QuadraticCase FromTwoDays(Random random)
    {
        var n = random.Next(4, 11);
        double[][] days = [.. Enumerable.Range(0, 2).Select(_ => Enumerable.Range(0, n)
            .Select(_ => Math.Round((random.NextDouble() - 0.5) * 0.04, 4)).ToArray())];
        double[][] hessian = [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n)
            .Select(j => days.Sum(day => day[Math.Max(i, j)] * day[Math.Min(i, j)])).ToArray())];
        return new(hessian, new double[n], [new Row(All(n, 1), 1, 1)], new double[n], All(n, 1));
    }

    private static double[] All(int count, double value) => [.. Enumerable.Repeat(value, count)];

    private static double[][] Diagonal(params double[] bends) =>
        [.. bends.Select((bend, i) => bends.Select((_, j) => i == j ? bend : 0).ToArray())];
}
