using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Statistics.CategoryNames;

namespace Covary.Numerics.Statistics;

/// <summary>
/// Turns records, such as house sales, into the design matrix of a model: a row for each record, with columns for the
/// inputs added by <see cref="Number"/> and <see cref="Category"/>.
/// </summary>
/// <remarks>
/// It learns the categories from these records, and <see cref="Row"/> puts a new record in the same columns.
/// <para>Number and Category return a new Inputs and leave this one as it was, so use the one they return.</para>
/// </remarks>
public sealed class Inputs<T>
{
    private readonly T[] _records;
    private readonly Input[] _inputs;

    /// <param name="records">The records to learn the categories from, one for each row of the matrix.</param>
    public Inputs(IReadOnlyList<T> records)
    {
        ArgumentNullException.ThrowIfNull(records);
        if (records.Count == 0) throw new ArgumentException("At least one record is required", nameof(records));

        // a copy, because a record added to the list later could have a category that was not learned
        _records = [.. records];
        _inputs = [];
    }

    private Inputs(T[] records, Input[] inputs)
    {
        _records = records;
        _inputs = inputs;
    }

    /// <summary>The name of each column, such as "area" or "district = morley".</summary>
    public string[] ColumnNames => [.. _inputs.SelectMany(input => input.ColumnNames)];

    /// <summary>Adds an input with one column. ToMatrix and Row throw if a value is null, NaN or infinite.</summary>
    public Inputs<T> Number(string name, Func<T, double?> value)
    {
        ArgumentNullException.ThrowIfNull(value);

        return With(new Input(name, [name], (record, index) =>
        {
            var number = value(record) ?? throw Missing(name, "missing", index);
            if (double.IsNaN(number)) throw Missing(name, "NaN", index, ", but must be finite");
            if (!double.IsFinite(number)) throw BadValue(name, $"{number}", index, ", but must be finite");

            return [number];
        }));
    }

    /// <summary>
    /// Adds an input with a column for each category, which is 1 for the records in that category and 0 for the rest.
    /// This is one-hot encoding, and the columns are dummy variables. They are in alphabetical order, capitals first.
    /// </summary>
    /// <param name="name">The name of the input.</param>
    /// <param name="value">The category of a record. For a bool or an enum, use ToString.</param>
    /// <param name="leaveOut">
    /// A category to give no column. A regression, such as <see cref="Regression.LinearRegression"/>, needs this, and
    /// each slope then compares a category with that one. To ask whether the categories matter at all, give
    /// <see cref="ColumnsOf"/> to its TestSlopes. For a kernel, keep them all.
    /// </param>
    /// <exception cref="ArgumentException">
    /// A category is missing, or two differ only in capitals or spaces, such as Morley and MORLEY.
    /// </exception>
    public Inputs<T> Category(string name, Func<T, string?> value, string? leaveOut = null)
    {
        ArgumentNullException.ThrowIfNull(value);

        // ordinal order compares character codes, so it is the same whatever the language of the computer
        string[] known =
        [
            .. _records
                .Select((record, i) => CategoryOf(record, i))
                .Distinct()
                .Order(StringComparer.Ordinal)
        ];
        CheckNoneAlike(known, $"'{name}'", nameof(value));
        var knownList = string.Join(", ", known);

        // the columns of all the categories add up to 1 in every row, so with the intercept of a regression they are
        // linearly dependent: adding 5 to it and taking 5 from each of their slopes changes nothing. One has to go
        // a kernel measures distance: any two categories are root(2) apart, but one left out is only 1 from the rest
        // a regression refuses all the columns, but a kernel cannot tell that one is missing, so the default is all
        if (leaveOut is not null && !known.Contains(leaveOut))
            throw new ArgumentException(
                $"'{leaveOut}' is not one of the categories of '{name}': {knownList}", nameof(leaveOut));

        string[] kept = [.. known.Where(category => category != leaveOut)];
        if (kept.Length == 0)
            throw new ArgumentException(
                $"'{name}' is '{leaveOut}' in every record, so leaving it out leaves no columns", nameof(leaveOut));

        return With(new Input(name, [.. kept.Select(category => $"{name} = {category}")], (record, index) =>
        {
            var found = CategoryOf(record, index);
            if (!known.Contains(found))
                throw BadValue(name, $"'{found}'", index, $", which is not one of its categories: {knownList}");

            return [.. kept.Select(category => category == found ? 1.0 : 0.0)];
        }));

        string CategoryOf(T record, int? index)
        {
            var category = value(record);

            return string.IsNullOrWhiteSpace(category) ? throw Missing(name, "missing", index) : category;
        }
    }

    /// <summary>
    /// The columns of an input, counted from 0, to pass to TestSlopes of a regression. For a month with 11 columns that
    /// comes after one number it is <c>1..12</c>, a range that leaves out its end, so columns 1 to 11.
    /// </summary>
    /// <exception cref="ArgumentException">There is no input with this name.</exception>
    public Range ColumnsOf(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        CheckHasInputs();

        var first = 0;
        foreach (var input in _inputs)
        {
            var end = first + input.ColumnNames.Length;
            if (input.Name == name) return first..end;

            first = end;
        }

        var names = string.Join(", ", _inputs.Select(input => input.Name));
        throw new ArgumentException($"There is no input called '{name}'. There are: {names}", nameof(name));
    }

    /// <summary>The design matrix, with one row for each record, in the order they were given.</summary>
    public Matrix<double> ToMatrix() =>
        Matrix<double>.From([.. _records.Select((record, i) => RowOf(record, i))]);

    /// <summary>The row for a new record, to predict at.</summary>
    /// <exception cref="ArgumentException">
    /// A value is missing or not finite, or is a category that was not learned.
    /// </exception>
    public double[] Row(T record) => RowOf(record, null);

    private double[] RowOf(T record, int? index)
    {
        CheckHasInputs();

        return [.. _inputs.SelectMany(input => input.Values(record, index))];
    }

    private void CheckHasInputs()
    {
        if (_inputs.Length == 0)
            throw new InvalidOperationException(
                "There are no inputs. Number and Category return a new Inputs, so use the one they return");
    }

    private Inputs<T> With(Input input)
    {
        ArgumentNullException.ThrowIfNull(input.Name, "name");
        if (_inputs.Any(other => other.Name == input.Name))
            throw new ArgumentException($"There is already an input called '{input.Name}'", "name");

        // a number called "district = morley" would look like a category of district
        var repeated = ColumnNames.Intersect(input.ColumnNames).FirstOrDefault();
        if (repeated is not null)
            throw new ArgumentException($"There is already a column called '{repeated}'", "name");

        return new Inputs<T>(_records, [.. _inputs, input]);
    }

    /// <summary>A gap in the records can be skipped, but not one in the new record given to Row.</summary>
    private static ArgumentException Missing(string name, string value, int? index, string rule = "") =>
        BadValue(
            name, value, index, index is null ? rule : $"{rule}. To leave out such records, call SkipMissing first");

    /// <summary>Says which record has the problem. The index is null for the new record given to Row.</summary>
    private static ArgumentException BadValue(string name, string value, int? index, string rule = "") =>
        index is null
            ? new ArgumentException($"'{name}' is {value} in the new record{rule}", "record")
            : new ArgumentException($"'{name}' is {value} in records[{index}]{rule}");

    /// <summary>Values gives one value for each column, from a record and its index.</summary>
    private sealed record Input(string Name, string[] ColumnNames, Func<T, int?, double[]> Values);
}
