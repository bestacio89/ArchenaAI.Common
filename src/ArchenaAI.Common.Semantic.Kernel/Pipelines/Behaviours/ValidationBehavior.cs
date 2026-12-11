using Microsoft.Extensions.Logging;

namespace ArchenaAI.Common.Semantic.Kernel.Pipelines.Behaviours;

/// <summary>
/// Legacy pass-through behavior retained for source compatibility.
/// Skill input and output validation is performed by
/// <see cref="ArchenaAI.Common.Semantic.Kernel.Skills.SkillRegistry"/>
/// at the skill execution boundary.
/// </summary>
[Obsolete("Skill validation is performed by SkillRegistry. Do not register this behavior.")]
public sealed class ValidationBehavior : KernelPipelineBehavior
{
    public ValidationBehavior(ILogger<ValidationBehavior> logger)
        : base(logger)
    {
    }

    protected override Task OnBeforeAsync(CancellationToken cancellationToken) =>
        Task.CompletedTask;

    protected override Task OnAfterAsync(CancellationToken cancellationToken) =>
        Task.CompletedTask;
}
