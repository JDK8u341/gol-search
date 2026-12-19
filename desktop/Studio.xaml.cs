using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;

public partial class Studio : Window
{
    [STAThread]
    public static void Main() => new Application().Run(new Studio());

    static readonly string[] Names = ["随机统计", "飞船搜索", "反应搜索", "图案验证", "规则分析", "性能测试", "工具信息"];
    static readonly string[] Modes = ["soup", "ship", "react", "verify", "rule-info", "bench", "rule-info"];
    static readonly string[] Icons = ["\uE9D9", "\uE724", "\uE8D4", "\uE73E", "\uE943", "\uE9F9", "\uE946"];
    static readonly string[] Help = [
        "运行随机初态，按出现次数统计稳定对象。",
        "设置速度和宽度范围，搜索能周期性平移的图案。",
        "选择 CFG 或 RLE 文件。选择催化搜索时需提供催化剂库。",
        "打开 RLE 文件，自动检测周期和位移，或指定参数进行验证。",
        "分析规则的邻域条件、对称性和编译内核。",
        "测量批处理和稀疏网格演化速度。",
        "检测当前设备可用的指令集和所选规则对应的内核。"
    ];
    static readonly Brush Blue = ColorOf("#365AD7"), Muted = ColorOf("#586984"), Ink = ColorOf("#18243D"),
        Line = ColorOf("#E6EBF3"), Teal = ColorOf("#078572"), Tint = ColorOf("#EEF3FF"), Red = ColorOf("#BF373E");
    static Brush ColorOf(string hex) => (Brush)new BrushConverter().ConvertFromString(hex)!;
    static string Local(string name) => Path.Combine(AppContext.BaseDirectory, name);
    readonly Dictionary<(int, string), string> history = new();
    readonly DispatcherTimer animation = new() { Interval = TimeSpan.FromMilliseconds(280) };
    readonly DispatcherTimer clock = new() { Interval = TimeSpan.FromMilliseconds(120) };
    readonly Stopwatch timer = new();
    readonly Dictionary<int, Report> reports = new();
    record Report(string Rule, string Text, string? Json, string Lut, double Seconds, string Source, bool Sample = false, bool Interrupted = false);
    int mode = -1;
    Process? active;
    bool stopped;
    Report? report;

    public Studio()
    {
        InitializeComponent();
        var decoder = new System.Windows.Media.Imaging.IconBitmapDecoder(new Uri("pack://application:,,,/GolDesktop;component/assets/Gol.ico"),
            System.Windows.Media.Imaging.BitmapCreateOptions.None, System.Windows.Media.Imaging.BitmapCacheOption.OnLoad);
        Brand.Source = decoder.Frames.MaxBy(frame => frame.PixelWidth);
        Width = Math.Min(Width, SystemParameters.WorkArea.Width - 18);
        Height = Math.Min(Height, SystemParameters.WorkArea.Height - 18);
        for (int i = 0; i < Names.Length; i++)
        {
            int index = i;
            var b = ActionButton(Names[i], Icons[i], () => SelectMode(index));
            b.Margin = new Thickness(2, 0, 0, 0);
            Nav.Children.Add(b);
        }
        SizeChanged += (_, _) =>
        {
            for (int i = 0; i < Names.Length; i++)
            {
                var b = (Button)Nav.Children[i];
                b.Padding = new Thickness(ActualWidth < 1120 ? 9 : 12, 10, ActualWidth < 1120 ? 9 : 12, 10);
                b.Content = ActualWidth < 1120 ? Names[i] : WithIcon(Names[i], Icons[i]);
            }
        };
        clock.Tick += (_, _) => RefreshMeter();
        Save.Content = WithIcon("导出结果", "\uE896");
        Details.Content = WithIcon("原始数据", "\uE943");
        SelectMode(0);
    }

    static TextBlock Label(string value, double size = 13, Brush? color = null, bool bold = false) =>
        new()
        {
            Text = value,
            FontSize = size,
            Foreground = color ?? Muted,
            VerticalAlignment = VerticalAlignment.Center,
            FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
            TextTrimming = TextTrimming.CharacterEllipsis
        };
    static TextBlock Glyph(string icon, double size = 15) => new()
    {
        Text = icon,
        FontSize = size,
        FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"),
        VerticalAlignment = VerticalAlignment.Center
    };
    static StackPanel WithIcon(string caption, string icon)
    {
        var row = new StackPanel { Orientation = Orientation.Horizontal };
        row.Children.Add(Glyph(icon));
        if (caption.Length > 0) row.Children.Add(new TextBlock { Text = caption, Margin = new Thickness(8, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
        return row;
    }
    static Button ActionButton(string text, string icon, Action? click = null)
    {
        var button = new Button { Content = WithIcon(text, icon) };
        System.Windows.Automation.AutomationProperties.SetName(button, text);
        if (click != null) button.Click += (_, _) => click();
        return button;
    }
    Border Card(UIElement child, int pad = 20) => new() { Style = (Style)Resources["Card"], Padding = new Thickness(pad), Child = child };
    static void Dock(DockPanel panel, UIElement item, Dock side = System.Windows.Controls.Dock.Top)
    {
        DockPanel.SetDock(item, side);
        panel.Children.Add(item);
    }
    void SetState(string state, string status, Brush? color = null)
    {
        State.Text = state;
        State.Foreground = color ?? Blue;
        Badge.Background = color == Teal ? ColorOf("#E1F7EF") : color == Red ? ColorOf("#FFEEEE") : Tint;
        Status.Text = status;
        Status.ToolTip = status;
    }
    void SelectMode(int index)
    {
        if (mode == index || active != null) return;
        string? rule = inputs.GetValueOrDefault("rule")?.Text;
        foreach (var (key, box) in inputs) history[(mode, key)] = box.Text;
        mode = index;
        if (mode == 6 && !string.IsNullOrWhiteSpace(rule)) history[(mode, "rule")] = rule;
        for (int i = 0; i < Nav.Children.Count; i++)
        {
            var button = (Button)Nav.Children[i];
            button.Background = i == mode ? Tint : Brushes.Transparent;
            button.Foreground = i == mode ? Blue : Muted;
            button.FontWeight = i == mode ? FontWeights.SemiBold : FontWeights.Normal;
        }
        MakeForm();
        Heading.Text = Names[mode];
        PanelTitle.Text = mode == 6 ? "检测设置" : "任务参数";
        Ready();
        if (mode == 6) { Execute(Run, new RoutedEventArgs()); return; }
        if (reports.TryGetValue(mode, out var last)) Display(last);
        else if (mode == 0 && File.Exists(Local("example.json")))
        {
            try { Display(new("B3/S23", "", File.ReadAllText(Local("example.json")), Patterns.Life, 0, "", true)); }
            catch (Exception e) { SetState("示例加载失败", e.Message, Red); }
        }
    }

    void Idle()
    {
        Fields.IsEnabled = Nav.IsEnabled = Defaults.IsEnabled = Run.IsEnabled = true;
        Run.Content = mode == 6 ? WithIcon("重新检测", "\uE72C") : WithIcon("开始运行", "\uE768");
        Run.Background = Blue;
    }
    void Ready()
    {
        animation.Stop();
        Idle();
        SetState("待运行", Help[mode]);
        report = null;
        Save.Visibility = Details.Visibility = Meter.Visibility = Visibility.Collapsed;
        Results.Children.Clear();
        var panel = new StackPanel { VerticalAlignment = VerticalAlignment.Center, HorizontalAlignment = HorizontalAlignment.Center };
        var icon = Glyph(Icons[mode], 36);
        icon.Foreground = Blue;
        icon.HorizontalAlignment = HorizontalAlignment.Center;
        panel.Children.Add(icon);
        var title = Label(Names[mode], 19, Ink, true);
        title.HorizontalAlignment = HorizontalAlignment.Center;
        title.Margin = new Thickness(0, 18, 0, 8);
        panel.Children.Add(title);
        panel.Children.Add(Label(Help[mode], 14));
        Results.Children.Add(Card(panel));
    }

    ProcessStartInfo Command(Dictionary<string, string> values, string file, string? copy)
    {
        var info = new ProcessStartInfo(Local("golx.exe"))
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            RedirectStandardInput = true,
            StandardInputEncoding = new UTF8Encoding(false)
        };
        info.Environment["GOL_DESKTOP_PROGRESS"] = "1";
        foreach (var (key, value) in values)
        {
            if (key is "json" or "out" or "partials") continue;
            bool empty = string.IsNullOrWhiteSpace(value);
            if (empty || (numericFields.Contains(key) && !EngineOptions.TryNumber(key, value, out _)))
            {
                var input = inputs[key];
                if (advanced != null && advancedDefaults.ContainsKey(key)) advanced.IsExpanded = true;
                Dispatcher.InvokeAsync(() => input.Row.BringIntoView());
                throw new ArgumentException(empty ? "请填写或选择" + input.Caption + "。" : input.Caption + " 数值无效");
            }
        }
        if (mode == 1 && Number("width") > Number("max-width"))
            throw new ArgumentException("起始宽度不能超过最大宽度。");
        string? json = mode is 0 or 1 or 2 or 4 or 6 ? file : null;
        foreach (string arg in EngineOptions.Arguments(Modes[mode], values, json, copy)) info.ArgumentList.Add(arg);
        return info;
    }

    void SaveOutput(string key, string? source, Dictionary<string, string> options)
    {
        if (source == null || !options.TryGetValue(key, out var path) || path.Length == 0) return;
        if (Directory.Exists(path)) throw new IOException("输出路径是文件夹，请选择文件。");
        bool exists = File.Exists(path);
        if (exists && MessageBox.Show(this, "是否覆盖已有文件？\n" + path, "保存结果", MessageBoxButton.YesNo,
            MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;
        File.Copy(source, path, exists);
        clearOutput[key]();
        Status.Text += "    ·    已保存 " + Path.GetFileName(path);
        Status.ToolTip = Status.Text;
    }

    async void Execute(object sender, RoutedEventArgs e)
    {
        if (active != null) { Stop(); return; }
        if (!fixedSeed[mode] && seedBox != null && inputs.TryGetValue("seed", out var field) && field.Enabled)
            seedBox.Text = NewSeed();
        var values = CurrentOptions();
        bool lines = mode is 1 or 2 && values.GetValueOrDefault("json", "").EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase);
        string file = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + (lines ? ".jsonl" : ".json"));
        string? copy = string.IsNullOrEmpty(values.GetValueOrDefault("out")) ? null : file + ".copy.json";
        try
        {
            var command = Command(values, file, copy);
            Ready();
            using var process = Process.Start(command)!;
            active = process;
            stopped = false;
            Run.Content = WithIcon("停止运行", "\uE71A");
            Run.Background = Red;
            Fields.IsEnabled = Nav.IsEnabled = Defaults.IsEnabled = false;
            StartProgress();
            var stdout = process.StandardOutput.ReadToEndAsync();
            var stderr = ReadEvents(process.StandardError);
            try
            {
                if (values.TryGetValue("paste", out string? content))
                    await process.StandardInput.WriteAsync(content);
                process.StandardInput.Close();
            }
            catch (IOException) when (process.HasExited || stopped) { }
            await process.WaitForExitAsync();
            string output = ((await stdout) + "\n" + (await stderr)).Trim();
            clock.Stop();
            timer.Stop();
            RefreshMeter();
            bool interrupted = stopped && mode is 1 or 2;
            if (interrupted)
            {
                done = captured.Count;
                RefreshMeter();
                var records = string.Join("\n", captured);
                output = $"已停止 solutions={done} nodes={nodes} elapsed={timer.Elapsed.TotalSeconds:F2}s\n" + records;
                File.WriteAllText(file, lines ? records : EngineOptions.FromLines(records));
            }
            else if (stopped || process.ExitCode != 0)
            {
                SetState(stopped ? "已停止" : "运行失败", stopped ? $"已运行 {timer.Elapsed.TotalSeconds:F2} 秒" : output, Red);
                if (!stopped)
                {
                    Results.Children.Clear();
                    Results.Children.Add(Card(Log(output)));
                }
                return;
            }
            string? json = File.Exists(file) ? await File.ReadAllTextAsync(file) : null;
            if (lines && json != null) json = EngineOptions.FromLines(json);
            string source = values.GetValueOrDefault("paste", "");
            if (mode == 3 && values.TryGetValue("rle", out var rle) && new FileInfo(rle).Length < 2000000)
                source = await File.ReadAllTextAsync(rle);
            if (mode == 3 && Number("period") == 0 && done > 0)
            {
                Unit.Text = "已检测到周期";
                Percent.Text = "完成";
                Count.Text = $"已检测 {done:N0} 代，上限 {Number("max-gen"):N0} 代";
                Busy.Value = 100;
            }
            Meter.Visibility = mode == 6 ? Visibility.Collapsed : Visibility.Visible;
            string canonical = Field(output, "rule");
            var data = new Report(canonical.Length > 0 ? canonical : inputs["rule"].Text.Trim(), output, json, lut, timer.Elapsed.TotalSeconds, source, Interrupted: interrupted);
            Display(data);
            reports[mode] = data;
            try
            {
                SaveOutput("json", file, values);
                SaveOutput("out", copy, values);
            }
            catch (Exception ex) { SetState("已完成，保存失败", ex.Message, Red); }
        }
        catch (Exception ex) { SetState("无法运行", ex.Message, Red); }
        finally
        {
            clock.Stop();
            timer.Stop();
            captured.Clear();
            active = null;
            Idle();
            foreach (var path in new[] { file, copy })
                if (path != null) try { File.Delete(path); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }

    void Stop()
    {
        try { if (active is { HasExited: false }) { active.Kill(true); stopped = true; Run.IsEnabled = false; } }
        catch (InvalidOperationException) { }
        catch (System.ComponentModel.Win32Exception ex) { SetState("无法停止", ex.Message, Red); }
    }
    protected override void OnClosed(EventArgs e) { Stop(); clock.Stop(); animation.Stop(); base.OnClosed(e); }
    static TextBox Log(string text) => new()
    {
        Text = text.Trim(),
        IsReadOnly = true,
        TextWrapping = TextWrapping.Wrap,
        FontFamily = new FontFamily("Consolas"),
        VerticalContentAlignment = VerticalAlignment.Top,
        VerticalScrollBarVisibility = ScrollBarVisibility.Auto
    };

    void ShowDetails(object sender, RoutedEventArgs e)
    {
        if (report == null) return;
        var win = new Window
        {
            Title = "原始数据 · " + Names[mode],
            Owner = this,
            Width = 760,
            Height = 550,
            WindowStartupLocation = WindowStartupLocation.CenterOwner
        };
        var tabs = new TabControl();
        if (report.Json != null) tabs.Items.Add(new TabItem { Header = "JSON", Content = Log(report.Json) });
        if (report.Text != "") tabs.Items.Add(new TabItem { Header = "引擎日志", Content = Log(report.Text) });
        win.Content = tabs;
        win.ShowDialog();
    }
    void Export(object sender, RoutedEventArgs e)
    {
        if (report == null) return;
        var dlg = new SaveFileDialog { FileName = Modes[mode], Filter = report.Json == null ? "Text|*.txt" : report.Sample ? "JSON|*.json" : mode is 1 or 2 ? "JSON|*.json|JSON Lines|*.jsonl|Text|*.txt" : "JSON|*.json|Text|*.txt" };
        if (dlg.ShowDialog(this) != true) return;
        try { File.WriteAllText(dlg.FileName, dlg.FilterIndex == 1 ? report.Json ?? report.Text : dlg.FilterIndex == 2 && mode is 1 or 2 ? EngineOptions.ToLines(report.Json!) : report.Text); }
        catch (Exception ex) { MessageBox.Show(this, ex.Message); }
    }
}
