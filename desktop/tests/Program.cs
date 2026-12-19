using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.RegularExpressions;

static void Check(bool ok, string message)
{
    if (!ok) throw new Exception(message);
    Console.WriteLine("OK " + message);
}
static Dispatch Simulate(string flags, bool life = true, bool b0 = false) =>
    Dispatch.Select(flags.Split(' ').Contains, life, b0);

PagerTests.Run();

const string wide = "avx512f avx512bw avx512dq avx512vl avx2";
const string full = wide + " avx512vpopcntdq bmi2";
Check(Simulate(full) == new Dispatch("AVX-512", "AVX-512", "AVX-512"), "full SIMD");
Check(Simulate(wide + " bmi2") == new Dispatch("AVX2", "AVX-512", "AVX2"), "no VPOPCNTDQ");
Check(Simulate("avx2 bmi2") == new Dispatch("AVX2", "AVX2", "AVX2"), "AVX2");
Check(Simulate("avx2") == new Dispatch("Scalar", "AVX2", "AVX2"), "no BMI2");
Check(Simulate("") == new Dispatch("Scalar", "Scalar", "未启用"), "scalar");
Check(Simulate(full, false).Tile == "未启用" && Simulate(full, false, true).StageA.StartsWith("跳过"), "special cases");
Check(Studio.AllowedSymmetries("c/3").SequenceEqual(["c1", "even", "odd", "gutter"]), "orthogonal choices");
Check(Studio.AllowedSymmetries("c/4d").SequenceEqual(["c1", "diag"]), "diagonal choices");
Check(Studio.AllowedSymmetries("(2,1)c/6").SequenceEqual(["c1"]), "oblique choices");
Check(Studio.AllowedSymmetries("(-1, 1)c/4").Contains("diag"), "signed velocity");

Directory.SetCurrentDirectory(AppContext.BaseDirectory);
var glider = Patterns.ReadRle(File.ReadAllText("glider.rle"));
var cells = glider;
for (int i = 0; i < 4; i++) cells = Patterns.Next(cells, Patterns.Life);
Check(cells.SetEquals(glider.Select(p => (p.X + 1, p.Y + 1))), "glider velocity");
Check(Patterns.Decode("xq4_153").Count == 5 && Patterns.Decode("xs4_33").Count == 4, "apgcode");
Check(Patterns.ReadRle("AB2C$A!").Count == 3, "LifeHistory states");
using var sample = JsonDocument.Parse(File.ReadAllText("example.json"));
foreach (var item in sample.RootElement.GetProperty("census").EnumerateObject())
{
    var pattern = Patterns.Decode(item.Name);
    if (pattern.Count == 0 || !Patterns.ReadRle(Patterns.Rle(pattern, "B3/S23")).SetEquals(pattern))
        throw new Exception("RLE " + item.Name);
}
Console.WriteLine("OK sample census round trips");

static async Task<(string Output, string Events)> Run(params string[] args)
{
    var info = new ProcessStartInfo(Path.GetFullPath("golx.exe"))
    {
        UseShellExecute = false,
        RedirectStandardError = true,
        RedirectStandardOutput = true,
        CreateNoWindow = true
    };
    info.Environment["GOL_DESKTOP_PROGRESS"] = "1";
    foreach (var arg in args) info.ArgumentList.Add(arg);
    using var p = Process.Start(info)!;
    var errors = p.StandardError.ReadToEndAsync();
    var stdout = p.StandardOutput.ReadToEndAsync();
    await p.WaitForExitAsync();
    if (p.ExitCode != 0) throw new Exception(await errors);
    return (await stdout, await errors);
}
var census = await Run("soup", "--soups", "17539", "--threads", "2");
var snapshots = Regex.Matches(census.Events, @"@golx soups (\d+)").Select(m => int.Parse(m.Groups[1].Value)).ToArray();
Check(snapshots.Length >= 2 && snapshots[0] < 17539 && snapshots.SequenceEqual(snapshots.Order()) && snapshots[^1] == 17539, "parallel sample totals");
Check(census.Events.Contains("@lut " + Patterns.Life), "golx B3/S23 LUT");
var ship = await Run("ship", "--velocity", "c/3", "--max-time", "1", "--sym", "even", "--width", "6", "--max-width", "8");
var react = await Run("react", "--input", "glider.rle", "--max-time", "1", "--threads", "2");
foreach (var (text, events) in new[] { ship, react })
{
    var match = Regex.Match(text, @"(?:solutions|outcomes)=(\d+) nodes=(\d+)");
    Check(match.Success && events.Trim().EndsWith($"@golx search {match.Groups[1]} {match.Groups[2]}"), "search counters match summary");
}
var bench = await Run("bench", "--soups", "63", "--gens", "256");
Check(bench.Events.Contains("@golx batches 8 ") && bench.Events.Contains("@golx sparse 512 "), "benchmark stages");
var verify = await Run("verify", "--rle", "glider.rle");
Check(verify.Events.Contains("@golx verify 4 "), "auto detection");
var rule = await Run("rule-info", "--rule", "B3/S2-i34q");
Check(rule.Events.Contains("@golx rule 3 ") && !rule.Events.Contains("@lut " + Patterns.Life), "INT rule");

Check(EngineOptions.TryNumber("max-time", "0.25", out _) && EngineOptions.TryNumber("max-solutions", "0", out _) &&
      EngineOptions.TryNumber("max-outcomes", "0", out _) && !EngineOptions.TryNumber("jumpahead", "0", out _), "option ranges");
Check(EngineOptions.FromLines("") == "[\n\n]" && EngineOptions.ToLines("[]") == "", "empty JSONL");
var temp = Directory.CreateTempSubdirectory("gol desktop ");
try
{
    string Dest(string name) => Path.Combine(temp.FullName, name);
    var soupFlags = new Dictionary<string, string>
    {
        ["rule"] = "B3/S23",
        ["soups"] = "64",
        ["seed"] = "test seed",
        ["sym"] = "C1",
        ["threads"] = "2",
        ["max-gen"] = "1000",
        ["stage-a-gen"] = "0",
        ["use-hashsoup"] = "0",
        ["sample-count"] = "3",
        ["allow-glider-peeling"] = "1"
    };
    var shipFlags = new Dictionary<string, string>
    {
        ["rule"] = "B3/S23",
        ["velocity"] = "c/3",
        ["width"] = "6",
        ["max-width"] = "8",
        ["sym"] = "even",
        ["threads"] = "1",
        ["lookahead"] = "3",
        ["jumpahead"] = "1",
        ["seed"] = "test",
        ["native-budget"] = "256",
        ["max-time"] = "0.6",
        ["max-solutions"] = "1"
    };
    var reactFlags = new Dictionary<string, string>
    {
        ["rule"] = "B3/S23",
        ["input"] = Dest("classic.txt"),
        ["classic"] = "1",
        ["size-width"] = "32",
        ["size-height"] = "31",
        ["max-changed"] = "12",
        ["min-period"] = "0",
        ["skip-fizzle"] = "1",
        ["skip-stable"] = "1",
        ["complete"] = "1",
        ["drop-incomplete"] = "1",
        ["max-outcomes"] = "4",
        ["max-time"] = "0.5",
        ["seed"] = "123",
        ["threads"] = "1",
        ["max-gen"] = "64"
    };
    var catFlags = new Dictionary<string, string>
    {
        ["rule"] = "B3/S23",
        ["input"] = "glider.rle",
        ["catalysts"] = "glider.rle",
        ["max-restore-gen"] = "20",
        ["max-time"] = "0.2"
    };
    File.WriteAllText(Dest("classic.txt"), "c3\nh3\nw3\nskipstable\nskipfizzle\nr40 40\nooo\n.1.\nooo!\n");
    var soupArgs = EngineOptions.Arguments("soup", soupFlags, Dest("s.json"), Dest("copy.json"));
    var shipArgs = EngineOptions.Arguments("ship", shipFlags, Dest("f.jsonl"), null);
    var reactArgs = EngineOptions.Arguments("react", reactFlags, Dest("r.jsonl"), null);
    var catArgs = EngineOptions.Arguments("react", catFlags, Dest("c.json"), null);
    await Run(soupArgs.ToArray());
    using var summary = JsonDocument.Parse(File.ReadAllText(Dest("s.json")));
    Check(summary.RootElement.GetProperty("sample_indices").GetArrayLength() == 3 &&
          File.ReadAllText(Dest("s.json")) == File.ReadAllText(Dest("copy.json")), "sample count and extra output");
    await Run(shipArgs.ToArray());
    string lines = File.ReadAllText(Dest("f.jsonl"));
    using var unpacked = JsonDocument.Parse(EngineOptions.FromLines(lines));
    Check(unpacked.RootElement.GetArrayLength() == 1 && EngineOptions.ToLines(unpacked.RootElement.GetRawText()).Length > 0, "ship JSONL");
    shipFlags["partials"] = "glider.rle\nglider.rle";
    var parts = EngineOptions.Arguments("ship", shipFlags, null, null);
    await Run(parts.ToArray());
    Check(parts.TakeLast(2).All(p => p == "glider.rle"), "multiple initial RLEs");
    await Run(reactArgs.ToArray());
    await Run(catArgs.ToArray());
    Check(reactArgs.Contains("32x31") && catArgs.Contains("catalyst") && File.Exists(Dest("r.jsonl")), "classic dr and catalyst flags");
    var verifyArgs = EngineOptions.Arguments("verify", new(){
        ["rule"]="B3/S23", ["rle"]="glider.rle", ["period"]="4", ["dx"]="1", ["dy"]="1", ["max-gen"]="1024"
    }, null, null);
    var benchArgs = EngineOptions.Arguments("bench", new(){
        ["rule"]="B3/S23", ["soups"]="32", ["threads"]="1", ["gens"]="128"
    }, null, null);
    var ruleArgs = EngineOptions.Arguments("rule-info", new(){["rule"]="B3/S23"}, Dest("rule.json"), null);
    await Run(verifyArgs.ToArray());
    await Run(benchArgs.ToArray());
    await Run(ruleArgs.ToArray());
    foreach (var argsForMode in new[] { soupArgs, shipArgs, reactArgs.Concat(catArgs).ToList(), verifyArgs, benchArgs, ruleArgs })
    {
        var help = await Run(argsForMode[0], "--help");
        var missing = Regex.Matches(help.Output, @"--[a-z][a-z-]*").Select(m => m.Value)
            .Except(["--gpu", "--help"]).Except(argsForMode).ToArray();
        Check(missing.Length == 0, argsForMode[0] + " CPU options" + (missing.Length == 0 ? "" : " missing " + string.Join(",", missing)));
    }
}
finally
{
    temp.Delete(true);
}
