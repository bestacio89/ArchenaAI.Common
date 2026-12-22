using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using FluentAssertions;
namespace ArchenaAI.Common.Kernel.Tests.Tests.Agents;
public sealed class AgentProfileContractTests
{
 [Fact] public void Constructor_DefensivelyCopiesCollectionsAndRequiresQaParticipation()
 {
  var responsibilities=new List<AgentResponsibility>{new("architecture.design","Design system architecture.")};
  var boundaries=new List<AgentBoundary>{new("authority.approval","Cannot approve its own architectural decisions.")};
  var profile=new AgentProfile("software-architect","Software Architect",AgentRole.SoftwareArchitect,"Own architectural analysis and recommendations.",responsibilities,boundaries,[AgentRole.QaLead],["architecture-decision-record"]);
  responsibilities.Clear();boundaries.Clear();
  profile.Responsibilities.Should().ContainSingle();profile.Boundaries.Should().ContainSingle();profile.RequiresQaParticipation.Should().BeTrue();
  profile.RequiredCollaborators.Should().ContainSingle().Which.Should().Be(AgentRole.QaLead);
 }
 [Fact] public void Constructor_RejectsDuplicateResponsibilityIdentifiers()
 {
  var action=()=>new AgentProfile("qa","QA Lead",AgentRole.QaLead,"Own quality assurance.",[new("review","Review requirements."),new("REVIEW","Review implementation.")],[new("approval","Cannot approve own work.")]);
  action.Should().Throw<ArgumentException>();
 }
 [Fact] public void Constructor_RejectsMissingResponsibilitiesOrBoundaries()
 {
  var noResponsibilities=()=>new AgentProfile("qa","QA",AgentRole.QaLead,"Quality assurance.",[],[new("approval","Cannot approve own work.")]);
  var noBoundaries=()=>new AgentProfile("qa","QA",AgentRole.QaLead,"Quality assurance.",[new("review","Review work.")],[]);
  noResponsibilities.Should().Throw<ArgumentException>();noBoundaries.Should().Throw<ArgumentException>();
 }
 [Fact] public void Registry_RejectsDuplicateIdsWithoutReplacingOriginal()
 {
  var registry=new AgentProfileRegistry();var original=CreateProfile("qa");registry.Register(original);
  var action=()=>registry.Register(CreateProfile("QA"));
  action.Should().Throw<InvalidOperationException>();registry.GetRequired("qa").Should().BeSameAs(original);
 }
 [Fact] public void Registry_ReturnsProfilesInStableIdentifierOrder()
 {
  var registry=new AgentProfileRegistry();registry.Register(CreateProfile("sre"));registry.Register(CreateProfile("backend"));
  registry.GetAll().Select(x=>x.Id).Should().Equal("backend","sre");
 }
 private static AgentProfile CreateProfile(string id)=>new(id,id,AgentRole.QaLead,"Review engineering quality.",[new("review","Review requirements and evidence.")],[new("self-approval","Cannot approve own work.")]);
}