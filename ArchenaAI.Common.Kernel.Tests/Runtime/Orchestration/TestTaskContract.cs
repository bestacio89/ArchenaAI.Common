using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;

internal static class TestTaskContract
{
    public static StructuredTaskContract Create(string taskId, string? assignedProfileId = null) =>
        new(
            taskId,
            1,
            $"correlation-{taskId}",
            "Execute a bounded engineering task.",
            "A test contract representing deterministic specialist work.",
            AgentRole.BackendDeveloper,
            [new TaskInputReference("input", "input://source", "text/plain")],
            [new TaskDeliverable("output", "A verified output artifact.", "text/plain")],
            [new TaskAcceptanceCriterion("acceptance", "The output is valid.", "Automated verification.")],
            Enum.GetValues<TaskQualityGate>().Select(gate => new TaskQualityRequirement(gate, $"QA review for {gate}.")),
            assignedAgentProfileId: assignedProfileId);
}

internal static class TestAgentProfile
{
    public static AgentProfile Create(string id, AgentRole role) =>
        new(
            id,
            $"{role} specialist",
            role,
            "Execute the assigned specialist responsibility.",
            [new AgentResponsibility("responsibility", "Perform the assigned work.")],
            [new AgentBoundary("authority", "Do not make binding human decisions.")]);
}
