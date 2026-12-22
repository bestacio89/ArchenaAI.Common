using System.Collections.Concurrent;
namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
/// <summary>Thread-safe profile registry that rejects duplicate identifiers instead of overwriting.</summary>
public sealed class AgentProfileRegistry
{
 private readonly ConcurrentDictionary<string,AgentProfile> _profiles=new(StringComparer.OrdinalIgnoreCase);
 public void Register(AgentProfile profile) { ArgumentNullException.ThrowIfNull(profile); if(!_profiles.TryAdd(profile.Id,profile)) throw new InvalidOperationException($"An agent profile with identifier '{profile.Id}' is already registered."); }
 public bool TryGet(string profileId,out AgentProfile? profile) { if(string.IsNullOrWhiteSpace(profileId)){profile=null;return false;} return _profiles.TryGetValue(profileId,out profile); }
 public AgentProfile GetRequired(string profileId) { if(string.IsNullOrWhiteSpace(profileId)) throw new ArgumentException("A profile identifier is required.",nameof(profileId)); return _profiles.TryGetValue(profileId,out var profile)?profile:throw new KeyNotFoundException($"Agent profile '{profileId}' is not registered."); }
 public IReadOnlyList<AgentProfile> GetAll()=>_profiles.Values.OrderBy(x=>x.Id,StringComparer.OrdinalIgnoreCase).ToArray();
}