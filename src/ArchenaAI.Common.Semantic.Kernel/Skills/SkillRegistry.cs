using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using System.Collections.Concurrent;
using System.Reflection;

namespace ArchenaAI.Common.Semantic.Kernel.Skills;

/// <summary>
/// Thread-safe registry for skills, with validation at the skill execution boundary.
/// </summary>
public sealed class SkillRegistry : ISkillRegistry
{
    private readonly ConcurrentDictionary<string, IArchenaSkill> _skills =
        new(StringComparer.OrdinalIgnoreCase);

    private readonly IPipelineExecutor _pipelineExecutor;

    public SkillRegistry(
        IPipelineExecutor pipelineExecutor,
        IEnumerable<IArchenaSkill> skills)
        : this(pipelineExecutor)
    {
        ArgumentNullException.ThrowIfNull(skills);

        foreach (var skill in skills)
        {
            Register(skill);
        }
    }

    public SkillRegistry(IPipelineExecutor pipelineExecutor)
    {
        _pipelineExecutor = pipelineExecutor
            ?? throw new ArgumentNullException(nameof(pipelineExecutor));
    }

    public IEnumerable<SkillDescriptor> GetAllDescriptors()
    {
        foreach (var skill in _skills.Values)
        {
            yield return skill.Descriptor;
        }
    }

    public bool TryGetDescriptor(string name, out SkillDescriptor? descriptor)
    {
        if (_skills.TryGetValue(name, out var skill))
        {
            descriptor = skill.Descriptor;
            return true;
        }

        descriptor = null;
        return false;
    }

    public bool TryGetSkill(string name, out IArchenaSkill? skill) =>
        _skills.TryGetValue(name, out skill);

    public void Register(IArchenaSkill skill)
    {
        ArgumentNullException.ThrowIfNull(skill);
        _skills[skill.Name] = skill;
    }

    public void RegisterFromAssembly(Assembly assembly)
    {
        ArgumentNullException.ThrowIfNull(assembly);

        foreach (var type in assembly.GetTypes())
        {
            if (!type.IsClass || type.IsAbstract ||
                type.GetCustomAttribute<SkillAttribute>() is null ||
                !typeof(IArchenaSkill).IsAssignableFrom(type))
            {
                continue;
            }

            if (Activator.CreateInstance(type, nonPublic: false) is not IArchenaSkill skill)
            {
                throw new InvalidOperationException(
                    $"Skill '{type.FullName}' must have a public parameterless constructor. " +
                    "For dependency-injected skills, register the implementation with AddSkill<TSkill>() " +
                    "or AddSkillsFromAssembly() and let the registry consume the DI skill collection.");
            }

            Register(skill);
        }
    }

    public async Task<SkillResult> ExecuteAsync(
        string skillName,
        SkillContext context,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(skillName);
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();

        if (!_skills.TryGetValue(skillName, out var skill))
        {
            throw new KeyNotFoundException($"Skill '{skillName}' not registered.");
        }

        ValidateInput(skill.Descriptor, context.Input);

        var result = await _pipelineExecutor.ExecuteAsync(
            executeAsync: () => skill.ExecuteAsync(context, cancellationToken),
            cancellationToken: cancellationToken).ConfigureAwait(false);

        ValidateOutput(skill.Descriptor, result);

        return result;
    }

    private static void ValidateInput(SkillDescriptor descriptor, object? input)
    {
        if (descriptor.InputType is null)
        {
            return;
        }

        if (input is null || !descriptor.InputType.IsInstanceOfType(input))
        {
            var actualType = input?.GetType().FullName ?? "null";
            throw new InvalidCastException(
                $"Skill '{descriptor.Name}' expected input type '{descriptor.InputType.FullName}', " +
                $"but received '{actualType}'.");
        }
    }

    private static void ValidateOutput(SkillDescriptor descriptor, SkillResult result)
    {
        ArgumentNullException.ThrowIfNull(result);

        if (!result.Success || descriptor.OutputType is null)
        {
            return;
        }

        if (result.Output is null)
        {
            if (descriptor.OutputType.IsValueType &&
                Nullable.GetUnderlyingType(descriptor.OutputType) is null)
            {
                throw new InvalidCastException(
                    $"Skill '{descriptor.Name}' returned null; expected '{descriptor.OutputType.FullName}'.");
            }

            return;
        }

        if (!descriptor.OutputType.IsInstanceOfType(result.Output))
        {
            throw new InvalidCastException(
                $"Skill '{descriptor.Name}' returned type '{result.Output.GetType().FullName}', " +
                $"expected '{descriptor.OutputType.FullName}'.");
        }
    }
}
