namespace Covary.Answers;

/// <summary>Questions about one part of Covary. A new class in Areas is all that another part needs.</summary>
/// <remarks>
/// Random inputs need a seed, as both versions are asked the same. If the answer is known beforehand, say so, and the
/// table shows which version is right.
/// </remarks>
internal interface IArea
{
    string Name { get; }

    IEnumerable<Question> Questions();
}
