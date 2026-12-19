using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using Microsoft.Win32;

public partial class Studio
{
    StackPanel? advancedHost;
    Expander? advanced;
    readonly Dictionary<string, Action> clearOutput = new();

    static string ParameterTip(string key) => key switch
    {
        "stage-a-gen" => "--stage-a-gen · 第一阶段演化代数，0 表示跳过",
        "sample-count" => "--sample-count · 在 JSON 中逐个记录前 N 个样本，0 表示不记录",
        "lookahead" => "--lookahead · 每次搜索向前检查的行数",
        "jumpahead" => "--jumpahead · 每步确认的行数",
        "native-budget" => "--native-budget · 转入 MiniCDCL 前的原生求解冲突预算",
        "max-time" => "--max-time · 支持小数秒，0 表示不限时",
        "max-solutions" or "max-outcomes" => "--" + key + " · 0 表示不限制结果数量",
        "size-width" or "size-height" => "--max-size · 最大扰动包围框的宽和高",
        "min-period" => "--min-period · 振荡器的最小报告周期，0 表示不限",
        "max-restore-gen" => "--max-restore-gen · 催化剂允许恢复的最大代数",
        "paste" => "通过标准输入传给 golx",
        "partials" => "作为飞船搜索的初始图案，可同时选择多个 RLE",
        _ => "--" + key
    };

    void UpdateHeader()
    {
        if (advanced == null || advancedHost != null) return;
        int count = advancedDefaults.Count(item => inputs.TryGetValue(item.Key, out var input) && input.Enabled && input.Text != item.Value);
        advanced.Header = WithIcon(count > 0 ? $"高级设置   ·   已改 {count} 项" : "高级设置", "\uE713");
    }

    void BuildAdvanced()
    {
        clearOutput.Clear();
        advancedHost = new StackPanel { Margin = new Thickness(1, 5, 1, 10) };
        advanced = new Expander
        {
            Header = WithIcon("高级设置", "\uE713"),
            Content = advancedHost,
            Margin = new Thickness(0, 15, 0, 0),
            Foreground = Blue,
            FontSize = 14
        };
        AutomationProperties.SetAutomationId(advanced, "Advanced");
        AutomationProperties.SetName(advanced, "高级设置");
        Fields.Children.Add(advanced);
        advanced.Expanded += (_, _) => Dispatcher.InvokeAsync(() =>
        {
            if (advanced?.IsExpanded == true) FormScroll.ScrollToVerticalOffset(advanced.TranslatePoint(new Point(), Fields).Y);
        });
        advanced.Collapsed += (_, _) => { UpdateHeader(); FormScroll.ScrollToTop(); };
        switch (mode)
        {
            case 0:
                Seed();
                Toggle("use-hashsoup", "使用 HashSoup", "关闭后改用快速随机数生成器，仅生成 C1 样本。", true);
                Numeric("stage-a-gen", "阶段 A 代数上限", 256);
                Numeric("max-gen", "最大代数", 25000);
                Numeric("sample-count", "保留明细的样本数", 100);
                Toggle("allow-glider-peeling", "允许剥离滑翔机", "允许引擎从演化区域中分离滑翔机。");
                break;
            case 1:
                var depth = Pair();
                Numeric("lookahead", "前瞻行数", 3, depth);
                Numeric("jumpahead", "步进行数", 1, depth);
                Numeric("native-budget", "原生求解冲突预算", 256);
                Seed();
                Paths("partials", "初始图案（可多选）");
                break;
            case 2:
                PasteOption();
                Toggle("classic", "经典 dr 格式", "强制以经典 Dean Hickerson dr 格式解析输入。");
                var bounds = Pair();
                Numeric("size-width", "最大宽度", 32, bounds);
                Numeric("size-height", "最大高度", 32, bounds);
                Numeric("max-restore-gen", "恢复代数上限", 32);
                Numeric("max-changed", "最大变化细胞数", 12);
                Numeric("min-period", "最小振荡周期", 0);
                Seed();
                Toggle("complete", "补全背景", "使用 MiniCDCL 尝试补全局部背景。", true);
                Toggle("drop-incomplete", "丢弃未补全结果", "仅保留背景补全成功的结果。");
                Toggle("skip-stable", "跳过静物", "过滤周期为 1 的稳定结果。");
                Toggle("skip-fizzle", "跳过无净变化结果", "过滤恢复到原始背景的结果。");
                break;
            case 3:
                Toggle("header-rule", "沿用 RLE 规则", "不传 --rule。文件未指定规则时引擎使用 B3/S23。");
                PasteOption();
                break;
        }
        if (mode is 0 or 1 or 2 or 4)
        {
            Paths("json", mode is 1 or 2 ? "自动保存 JSON / JSONL" : "自动保存 JSON");
            if (mode == 0) Paths("out", "额外 JSON 副本");
        }
        var inspect = ActionButton("查看命令与帮助", "\uE756", ShowCommand);
        inspect.FontSize = 13;
        inspect.Margin = new Thickness(0, 14, 0, 0);
        advancedHost.Children.Add(inspect);
        advancedHost.AddHandler(System.Windows.Controls.Primitives.TextBoxBase.TextChangedEvent, new TextChangedEventHandler((_, _) => UpdateHeader()));
        advancedHost = null;
    }

    void PasteOption()
    {
        Toggle("stdin", "直接粘贴内容", "使用标准输入代替文件。");
        var text = new TextBox
        {
            Text = Initial("paste", ""),
            AcceptsReturn = true,
            Height = 110,
            TextWrapping = TextWrapping.Wrap,
            FontFamily = new FontFamily("Consolas"),
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalContentAlignment = VerticalAlignment.Top
        };
        AddParameter("paste", mode == 3 ? "RLE 内容" : "输入内容", text, () => text.Text);
    }

    void Toggle(string key, string name, string hint, bool initial = false)
    {
        var check = new CheckBox
        {
            IsChecked = Initial(key, initial ? "1" : "0") == "1",
            Content = name,
            FontSize = 13,
            Margin = new Thickness(0, 5, 0, 0),
            ToolTip = (key is "stdin" or "header-rule" ? "" : "--" + key + " · ") + hint
        };
        AutomationProperties.SetAutomationId(check, key);
        inputs.Add(key, new(name, check, () => check.IsChecked == true ? "1" : "0"));
        advancedHost!.Children.Add(check);
        check.Checked += (_, _) => UpdateVisibility();
        check.Unchecked += (_, _) => UpdateVisibility();
    }

    void Paths(string key, string title)
    {
        bool partials = key == "partials";
        string paths = Initial(key, "");
        var name = Label("", 12, Blue);
        name.Margin = new Thickness(6, 0, 0, 0);
        var row = new DockPanel();
        Dock(row, Glyph(partials ? "\uE8E5" : "\uE74E"), System.Windows.Controls.Dock.Left);
        row.Children.Add(name);
        var choose = new Button
        {
            Background = Tint,
            Foreground = Blue,
            Content = row,
            Height = 35,
            Padding = new Thickness(8, 3, 8, 3),
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            AllowDrop = partials
        };
        var clear = new Button { Content = "清除", Padding = new Thickness(4, 1, 4, 1), FontSize = 12, Background = Brushes.Transparent, Foreground = Blue };
        void Apply(string value)
        {
            paths = value;
            UpdateHeader();
            var files = value.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            name.Text = files.Length switch { 0 => partials ? "选择或拖入 RLE" : "选择保存位置", 1 => Path.GetFileName(files[0]), _ => $"已选 {files.Length} 个图案" };
            choose.ToolTip = files.Length == 0 ? ParameterTip(key) : value;
            clear.Visibility = files.Length == 0 ? Visibility.Collapsed : Visibility.Visible;
        }
        Apply(paths);
        clear.Click += (_, _) => Apply("");
        if (!partials) clearOutput[key] = () => Apply("");
        choose.Click += (_, _) =>
        {
            if (partials)
            {
                var open = new OpenFileDialog { Filter = "RLE 图案|*.rle|全部文件|*.*", Multiselect = true };
                if (open.ShowDialog(this) == true) Apply(string.Join('\n', open.FileNames));
            }
            else
            {
                var save = new SaveFileDialog
                {
                    FileName = Modes[mode] + (key == "out" ? "-copy" : ""),
                    OverwritePrompt = false,
                    Filter = mode is 1 or 2 ? "JSON|*.json|JSON Lines|*.jsonl" : "JSON|*.json"
                };
                if (save.ShowDialog(this) == true) Apply(save.FileName);
            }
        };
        choose.Drop += (_, e) =>
        {
            if (partials && e.Data.GetData(DataFormats.FileDrop) is string[] files && files.All(File.Exists))
                Apply(string.Join('\n', files));
        };
        AddParameter(key, title, choose, () => paths, extra: clear);
    }

    Dictionary<string, string> CurrentOptions() => inputs.Where(p => p.Value.Enabled).ToDictionary(p => p.Key, p => p.Value.Text);

    async void ShowCommand()
    {
        try
        {
            string modeName = Modes[mode];
            var values = CurrentOptions();
            var args = EngineOptions.Arguments(modeName, values, values.GetValueOrDefault("json"), values.GetValueOrDefault("out"), true);
            string cmd = "golx " + string.Join(" ", args.Select(x => x.Any(char.IsWhiteSpace) || x.IndexOfAny(['(', ')', '&', '|', '<', '>', '"']) >= 0 ? "\"" + x.Replace("\"", "\\\"") + "\"" : x));
            var info = new ProcessStartInfo(Local("golx.exe")) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true };
            info.ArgumentList.Add(modeName);
            info.ArgumentList.Add("--help");
            using var process = Process.Start(info)!;
            string help = await process.StandardOutput.ReadToEndAsync();
            if (!IsVisible) return;
            var text = string.Join("\n", help.Split('\n').Where(line => !line.Contains("--gpu")));
            var dialog = new Window { Title = "命令与帮助 · " + modeName, Owner = this, Width = 740, Height = 530, WindowStartupLocation = WindowStartupLocation.CenterOwner };
            var panel = new DockPanel { Margin = new Thickness(18) };
            var command = Log(cmd);
            command.Margin = new Thickness(0, 8, 0, 14);
            command.MaxHeight = 138;
            Dock(panel, Label("当前参数（省略界面内部的临时文件）", 14, Ink, true));
            Dock(panel, command);
            panel.Children.Add(Log(text));
            dialog.Content = panel;
            dialog.ShowDialog();
        }
        catch (Exception ex) { SetState("帮助加载失败", ex.Message, Red); }
    }
}
