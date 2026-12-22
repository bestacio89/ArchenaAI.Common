using System.Collections.ObjectModel;
namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>Shared validation and defensive-copy helpers for immutable Kernel contracts.</summary>
internal static class ContractValidation
{
 public static string RequiredText(string? value,string parameterName)=>string.IsNullOrWhiteSpace(value)?throw new ArgumentException("A non-empty value is required.",parameterName):value.Trim();
 public static string RequiredIdentifier(string? value,string parameterName){var id=RequiredText(value,parameterName);if(id.Any(char.IsControl))throw new ArgumentException("Identifiers cannot contain control characters.",parameterName);return id;}
 public static IReadOnlyList<T> RequiredUniqueItems<T>(IEnumerable<T>? values,Func<T,string> keySelector,string parameterName)
 {
  ArgumentNullException.ThrowIfNull(values,parameterName);ArgumentNullException.ThrowIfNull(keySelector);var items=values.ToArray();
  if(items.Length==0)throw new ArgumentException("At least one item is required.",parameterName);
  if(items.Any(item=>item is null))throw new ArgumentException("Collections cannot contain null items.",parameterName);
  var keys=items.Select(keySelector).ToArray();if(keys.Any(string.IsNullOrWhiteSpace)||keys.Distinct(StringComparer.OrdinalIgnoreCase).Count()!=keys.Length)throw new ArgumentException("Collection identifiers must be non-empty and unique.",parameterName);
  return new ReadOnlyCollection<T>(items);
 }
 public static IReadOnlyList<T> OptionalUniqueItems<T>(IEnumerable<T>? values,string parameterName) where T:struct {var items=values?.ToArray()??[];if(items.Distinct().Count()!=items.Length)throw new ArgumentException("Collection values must be unique.",parameterName);return new ReadOnlyCollection<T>(items);}
 public static IReadOnlyList<string> OptionalUniqueTextItems(IEnumerable<string>? values,string parameterName){var items=values?.Select(x=>RequiredText(x,parameterName)).ToArray()??[];if(items.Distinct(StringComparer.OrdinalIgnoreCase).Count()!=items.Length)throw new ArgumentException("Collection values must be unique.",parameterName);return new ReadOnlyCollection<string>(items);}
}