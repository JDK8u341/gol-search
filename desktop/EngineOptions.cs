using System.Globalization;
using System.IO;
using System.Text.Json;

internal static class EngineOptions
{
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    public static (decimal Min, decimal Max) Bounds(string key) => key switch
    {
        "dx" or "dy" => (int.MinValue, int.MaxValue),
        "width" or "max-width" => (1, 61),
        "stage-a-gen" or "min-period" => (0, int.MaxValue),
        "max-time" => (0, decimal.MaxValue - 1),
        "max-outcomes" or "max-solutions" or "sample-count" or "native-budget" => (0, ulong.MaxValue),
        "soups" => (1, long.MaxValue),
        "threads" => (1, Environment.ProcessorCount),
        _ => (1, int.MaxValue)
    };

    public static bool TryNumber(string key, string raw, out decimal number)
    {
        var style = NumberStyles.Integer;
        if (key == "max-time") style |= NumberStyles.AllowDecimalPoint;
        var (min, max) = Bounds(key);
        return decimal.TryParse(raw, style, Invariant, out number) && number >= min && number <= max;
    }

    public static List<string> Arguments(string mode, Dictionary<string, string> values, string? json, string? extra, bool preview = false)
    {
        var args = new List<string> { mode };
        if (mode == "react") args.AddRange(["--mode", values.ContainsKey("catalysts") ? "catalyst" : "drifter"]);
        foreach (var (key, raw) in values)
        {
            string value = raw.Trim();
            switch (key)
            {
                case "json" or "out" or "partials" or "stdin" or "header-rule" or "size-height":
                    continue;
                case "classic" or "drop-incomplete" or "skip-stable" or "skip-fizzle":
                    if (value == "1") args.Add("--" + key);
                    continue;
                case "paste":
                    args.AddRange([mode == "react" ? "--input" : "--rle", "-"]);
                    continue;
                case "size-width":
                    args.AddRange(["--max-size", value + "x" + values["size-height"].Trim()]);
                    continue;
                case "input" or "rle" or "catalysts":
                    if (!preview && !File.Exists(value)) throw new FileNotFoundException("找不到文件 " + value);
                    if (value == "") value = "<文件>";
                    break;
                case "seed" or "sym" or "velocity" or "rule" or "complete" or "use-hashsoup" or "allow-glider-peeling":
                    break;
                default:
                    if (TryNumber(key, value, out var n)) value = n.ToString(Invariant);
                    else if (!preview) throw new ArgumentException("--" + key + " 数值无效");
                    break;
            }
            args.AddRange(["--" + key, value]);
        }
        if (!string.IsNullOrEmpty(json)) args.AddRange(["--json", json]);
        if (!string.IsNullOrEmpty(extra)) args.AddRange(["--out", extra]);
        if (values.TryGetValue("partials", out var paths))
            foreach (var path in paths.Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                if (!preview && !File.Exists(path)) throw new FileNotFoundException("找不到初始图案 " + path);
                args.Add(path);
            }
        return args;
    }

    public static string FromLines(string jsonl) => "[\n" + string.Join(",\n", jsonl.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)) + "\n]";
    public static string ToLines(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return string.Concat(doc.RootElement.EnumerateArray().Select(item => JsonSerializer.Serialize(item) + "\n"));
    }
}
