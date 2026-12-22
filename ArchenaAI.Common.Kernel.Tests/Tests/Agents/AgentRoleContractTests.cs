using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Tests.Agents;

public sealed class AgentRoleContractTests
{
    [Fact]
    public void DatabaseAdministrator_IsAnExplicitSpecialistRole()
    {
        Enum.IsDefined(AgentRole.DatabaseAdministrator).Should().BeTrue();
        Enum.GetName(AgentRole.DatabaseAdministrator).Should().Be("DatabaseAdministrator");
    }

    [Fact]
    public void DatabaseAdministrator_IsDistinctFromBackendAndDataEngineering()
    {
        AgentRole.DatabaseAdministrator.Should().NotBe(AgentRole.BackendDeveloper);
        AgentRole.DatabaseAdministrator.Should().NotBe(AgentRole.DataEngineer);
    }

    [Fact]
    public void AddingDatabaseAdministrator_PreservesExistingCustomEnumValue()
    {
        ((int)AgentRole.Custom).Should().Be(13);
        ((int)AgentRole.DatabaseAdministrator).Should().Be(14);
    }
}
