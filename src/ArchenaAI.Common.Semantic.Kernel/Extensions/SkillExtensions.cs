using ArchenaAI.Common.Semantic.Kernel.Skills;
using ArchenaAI.Common.Semantic.Kernel.Skills.BuiltIns;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using System.Reflection;

namespace ArchenaAI.Common.Semantic.Kernel.Extensions;

/// <summary>
/// Registers skill implementations for dependency-injected execution.
/// </summary>
public static class SkillExtensions
{
    /// <summary>
    /// Registers attributed skill implementations from an assembly.
    /// </summary>
    public static IServiceCollection AddSkillsFromAssembly(
        this IServiceCollection services,
        Assembly assembly)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(assembly);

        var skillTypes = assembly.GetTypes()
            .Where(type =>
                type is { IsClass: true, IsAbstract: false } &&
                typeof(IArchenaSkill).IsAssignableFrom(type) &&
                type.GetCustomAttribute<SkillAttribute>() is not null);

        foreach (var skillType in skillTypes)
        {
            services.TryAddEnumerable(
                ServiceDescriptor.Scoped(typeof(IArchenaSkill), skillType));
        }

        return services;
    }

    /// <summary>
    /// Registers a skill implementation once in the scoped skill collection.
    /// </summary>
    public static IServiceCollection AddSkill<TSkill>(this IServiceCollection services)
        where TSkill : class, IArchenaSkill
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddEnumerable(ServiceDescriptor.Scoped<IArchenaSkill, TSkill>());
        return services;
    }

    /// <summary>
    /// Registers the built-in semantic skills.
    /// </summary>
    public static IServiceCollection AddDefaultSkills(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);

        services.AddSkill<ReasoningSkill>();
        services.AddSkill<ReflectionSkill>();
        services.AddSkill<CorrectionSkill>();
        services.AddSkill<SummarizationSkill>();
        services.AddSkill<PlanningSkill>();

        return services;
    }
}
