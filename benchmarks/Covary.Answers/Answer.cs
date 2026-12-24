namespace Covary.Answers;

/// <summary>What one version of Covary said to a question: numbers or an error.</summary>
/// <param name="Inputs">The numbers that went in. Both versions have the same, also if a member has a new name.</param>
/// <param name="IsRight">Null where nobody knows the answer.</param>
/// <param name="Within">How far apart two answers can be and still count as the same.</param>
internal sealed record Answer(
    string Area, string Inputs, string Question, double[] Numbers, string? Error, bool? IsRight, string Known,
    double Within);
