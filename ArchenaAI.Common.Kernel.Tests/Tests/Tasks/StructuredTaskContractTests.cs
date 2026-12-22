using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Tasks;
using FluentAssertions;
namespace ArchenaAI.Common.Kernel.Tests.Tests.Tasks;
public sealed class StructuredTaskContractTests
{
 [Fact] public void Constructor_AcceptsCompleteContractAndDefensivelyCopiesCollections()
 {
  var deliverables=new List<TaskDeliverable>{new("implementation","Production implementation.","text/x-csharp")};
  var contract=CreateContract(deliverables:deliverables);deliverables.Clear();
  contract.Deliverables.Should().ContainSingle();contract.QualityRequirements.Should().HaveCount(Enum.GetValues<TaskQualityGate>().Length);
  contract.QualityRequirements.Should().OnlyContain(x=>x.IsMandatory&&x.RequiredRole==AgentRole.QaLead);contract.Version.Should().Be(1);
 }
 [Fact] public void Constructor_RejectsMissingMandatoryQaGate()
 {
  var requirements=Enum.GetValues<TaskQualityGate>().Where(x=>x!=TaskQualityGate.FinalDisposition).Select(x=>new TaskQualityRequirement(x,$"QA gate: {x}."));
  var action=()=>CreateContract(qualityRequirements:requirements);
  action.Should().Throw<ArgumentException>().WithMessage("*FinalDisposition*");
 }
 [Fact] public void Constructor_RejectsSelfDependency()
 {
  var action=()=>CreateContract(dependencies:[new TaskDependency("task-1","Must be completed first.")]);
  action.Should().Throw<ArgumentException>().WithMessage("*cannot depend on itself*");
 }
 [Fact] public void Constructor_RejectsDuplicateAcceptanceCriteria()
 {
  var action=()=>CreateContract(acceptanceCriteria:[new("build","Build succeeds.","Release build."),new("BUILD","Tests pass.","Automated tests.")]);
  action.Should().Throw<ArgumentException>();
 }
 [Fact] public void Constructor_RejectsNonPositiveVersion(){var action=()=>CreateContract(version:0);action.Should().Throw<ArgumentOutOfRangeException>();}
 [Fact] public void Constructor_RejectsMissingAcceptanceCriteria(){var action=()=>CreateContract(acceptanceCriteria:[]);action.Should().Throw<ArgumentException>();}
 [Fact] public void Constructor_RejectsUndefinedResponsibleRole(){var action=()=>CreateContract(responsibleRole:(AgentRole)999);action.Should().Throw<ArgumentOutOfRangeException>();}
 private static StructuredTaskContract CreateContract(int version=1,IEnumerable<TaskDeliverable>? deliverables=null,IEnumerable<TaskAcceptanceCriterion>? acceptanceCriteria=null,IEnumerable<TaskQualityRequirement>? qualityRequirements=null,IEnumerable<TaskDependency>? dependencies=null,AgentRole responsibleRole=AgentRole.BackendDeveloper)=>
  new("task-1",version,"correlation-1","Implement the task contract model.","Define immutable, verifiable engineering work.",responsibleRole,
   [new("design","docs/design.md","text/markdown")],
   deliverables??[new("implementation","Production implementation.","text/x-csharp")],
   acceptanceCriteria??[new("build","Build succeeds.","Release build."),new("tests","Tests pass.","Automated test suite.")],
   qualityRequirements??Enum.GetValues<TaskQualityGate>().Select(x=>new TaskQualityRequirement(x,$"QA review at {x}.")),
   dependencies,[new("technical","Remain compatible with .NET 10.")],
   [new("scope","Requirements may change.",TaskRiskLevel.Moderate,"Version the contract.")],
   [new("architecture",HumanAuthorityRole.SoftwareArchitect,"Approve cross-cutting architectural decisions.",true)]);
}