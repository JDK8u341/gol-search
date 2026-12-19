using System.IO;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using Microsoft.Win32;

public partial class Studio
{
    sealed record Parameter(string Caption, FrameworkElement Row, Func<string> Read)
    {
        public bool Enabled => Row.Visibility == Visibility.Visible;
        public string Text => Read();
    }
    readonly Dictionary<string, Parameter> inputs = new();
    readonly bool[] alternate = new bool[Names.Length];
    static readonly string[] Rules = ["B3/S23", "B36/S23", "B3/S2-i34q", "B2/S", "B3678/S34678"];
    static readonly string[] SoupSymmetries = [
        "C1","C2_1","C2_2","C2_4","C4_1","C4_4","D2_+1","D2_+2","D2_x","D2_xo",
        "D4_+1","D4_+2","D4_+4","D4_x1","D4_x4","D8_1","D8_4","10x10","D2_+1_gO1s0"
    ];
    static readonly Dictionary<string, string> ShipSymmetries = new()
    {
        ["c1"] = "无对称限制",
        ["even"] = "偶数轴",
        ["odd"] = "奇数轴",
        ["gutter"] = "中央空列",
        ["diag"] = "对角线"
    };

    void Reset(object sender, RoutedEventArgs e)
    {
        foreach (string key in inputs.Keys) history.Remove((mode, key));
        alternate[mode] = false;
        fixedSeed[mode] = false;
        MakeForm();
        if (mode == 6) Execute(sender, e);
    }

    void MakeForm()
    {
        numericFields.Clear();
        advancedDefaults.Clear();
        advancedHost = null;
        inputs.Clear();
        Fields.Children.Clear();
        FormScroll.ScrollToTop();
        var rule = Preset("rule", "演化规则", Rules, "B3/S23");
        rule.ToolTip = "从列表选择，或输入 B/S、INT、MAP 规则";
        switch (mode)
        {
            case 0:
                Numeric("soups", "样本数", 1024);
                Choices("sym", "对称性", SoupSymmetries, "C1");
                Threads();
                break;
            case 1:
                var velocity = Preset("velocity", "速度", ["c/2", "c/3", "c/4", "c/5", "2c/5", "c/4d", "(2,1)c/6"], "c/3");
                velocity.ToolTip = "选择常用速度，或直接输入速度向量";
                var symmetry = Choices("sym", "对称性", ShipSymmetries.Keys, "even");
                void MatchDirection()
                {
                    var valid = AllowedSymmetries(velocity.Text);
                    foreach (ComboBoxItem item in symmetry.Items) item.IsEnabled = valid.Contains((string)item.Tag);
                    if (symmetry.SelectedItem is ComboBoxItem { IsEnabled: false }) symmetry.SelectedValue = "c1";
                }
                MatchDirection();
                velocity.AddHandler(TextBoxBase.TextChangedEvent, new TextChangedEventHandler((_, _) => MatchDirection()));
                velocity.DropDownClosed += (_, _) => MatchDirection();
                var widths = Pair();
                Numeric("width", "起始宽度", 6, widths);
                Numeric("max-width", "最大宽度", 8, widths);
                var shipLimits = Pair();
                Numeric("max-time", "限时（秒）", 30, shipLimits);
                Numeric("max-solutions", "解的数量", 1, shipLimits);
                Threads();
                break;
            case 2:
                Switch("漂移搜索", "催化搜索");
                FilePicker("input", "输入文件");
                FilePicker("catalysts", "催化剂库");
                Numeric("max-gen", "最大代数", 64);
                var reactLimits = Pair();
                Numeric("max-time", "限时（秒）", 30, reactLimits);
                Numeric("max-outcomes", "结果上限", 64, reactLimits);
                Threads();
                break;
            case 3:
                FilePicker("rle", "RLE 文件");
                Switch("自动检测", "指定周期");
                Numeric("max-gen", "最大代数", 1024);
                Numeric("period", "预期周期", 1);
                var offsets = Pair();
                Numeric("dx", "水平位移", 0, offsets);
                Numeric("dy", "垂直位移", 0, offsets);
                break;
            case 4 or 6:
                var note = Label("可从列表选择常用规则，或直接输入 B/S、INT、MAP 规则后按回车。");
                note.TextWrapping = TextWrapping.Wrap;
                note.LineHeight = 22;
                note.Margin = new Thickness(0, 12, 0, 0);
                Fields.Children.Add(note);
                rule.DropDownClosed += (_, _) =>
                {
                    if (active == null && inputs.TryGetValue("rule", out var current) && current.Text == rule.Text
                        && rule.SelectedItem != null && report?.Rule != rule.Text) Execute(Run, new RoutedEventArgs());
                };
                break;
            case 5:
                Numeric("soups", "样本数", 8192);
                Numeric("gens", "代数", 256);
                Threads();
                break;
        }
        BuildAdvanced();
        UpdateVisibility();
    }

    internal static string[] AllowedSymmetries(string velocity)
    {
        string v = string.Concat(velocity.Where(c => !char.IsWhiteSpace(c)));
        var pair = v.Split('/')[0].TrimEnd('c', 'C').Trim('(', ')').Split(',');
        bool diagonal = v.EndsWith('d') || v.EndsWith('D');
        if (pair.Length == 2 && int.TryParse(pair[0], out int x) && int.TryParse(pair[1], out int y))
        {
            diagonal = Math.Abs((long)x) == Math.Abs((long)y);
            if (!diagonal && x != 0 && y != 0) return ["c1"];
        }
        return diagonal ? ["c1", "diag"] : ["c1", "even", "odd", "gutter"];
    }

    void UpdateVisibility()
    {
        foreach (var (key, input) in inputs)
        {
            bool visible = key switch
            {
                "period" or "dx" or "dy" or "catalysts" or "max-restore-gen" => alternate[mode],
                "classic" or "max-changed" or "complete" or "skip-stable" or "skip-fizzle" or "min-period" => !alternate[mode],
                "drop-incomplete" => !alternate[mode] && On("complete", true),
                "seed" when mode == 2 => !alternate[mode],
                "sym" when mode == 0 => On("use-hashsoup", true),
                "input" or "rle" => !On("stdin", false),
                "paste" => On("stdin", false),
                "rule" when mode == 3 => !On("header-rule", false),
                "max-gen" when mode == 3 => !alternate[mode],
                _ => true
            };
            input.Row.Visibility = visible ? Visibility.Visible : Visibility.Collapsed;
        }
        UpdateHeader();
    }

    bool On(string key, bool fallback = false) => inputs.TryGetValue(key, out var input) ? input.Text == "1" : fallback;
    readonly HashSet<string> numericFields = new();
    readonly Dictionary<string, string> advancedDefaults = new();

    string Initial(string key, string fallback)
    {
        if (advancedHost != null) advancedDefaults[key] = fallback;
        return history.GetValueOrDefault((mode, key), fallback);
    }

    UniformGrid Pair()
    {
        var pair = new UniformGrid { Rows = 1, Columns = 2, Margin = new Thickness(-3, 0, -3, 0) };
        (advancedHost ?? Fields).Children.Add(pair);
        return pair;
    }

    void AddParameter(string key, string caption, FrameworkElement editor, Func<string> read, Panel? parent = null, UIElement? extra = null)
    {
        var group = new StackPanel { Margin = parent == null ? new Thickness(0, 11, 0, 0) : new Thickness(3, 11, 3, 0) };
        var title = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
        if (extra != null) Dock(title, extra, System.Windows.Controls.Dock.Right);
        title.Children.Add(Label(caption));
        group.Children.Add(title);
        group.Children.Add(editor);
        (parent ?? advancedHost ?? Fields).Children.Add(group);
        inputs.Add(key, new(caption, group, read));
        group.ToolTip = ParameterTip(key);
        AutomationProperties.SetName(editor, caption);
        AutomationProperties.SetAutomationId(editor, key);
        editor.KeyDown += (_, e) =>
        {
            if (key != "paste" && e.Key == Key.Enter && active == null && editor is not ComboBox { IsDropDownOpen: true })
            {
                e.Handled = true;
                Execute(Run, e);
            }
        };
    }

    ComboBox Preset(string key, string caption, string[] choices, string fallback)
    {
        var combo = new ComboBox { IsEditable = true, IsTextSearchEnabled = false, ItemsSource = choices, Text = Initial(key, fallback) };
        AddParameter(key, caption, combo, () => combo.Text);
        return combo;
    }

    ComboBox Choices(string key, string caption, IEnumerable<string> choices, string fallback)
    {
        var combo = new ComboBox { SelectedValuePath = "Tag" };
        foreach (string value in choices)
        {
            string name = ShipSymmetries.TryGetValue(value, out var label) ? $"{label}   ·   {value}" : value;
            combo.Items.Add(new ComboBoxItem { Content = name, Tag = value });
        }
        combo.SelectedValue = Initial(key, fallback);
        AddParameter(key, caption, combo, () => combo.SelectedValue as string ?? "");
        return combo;
    }

    void Switch(string first, string second)
    {
        var options = new UniformGrid { Rows = 1 };
        void Select(bool useSecond)
        {
            alternate[mode] = useSecond;
            foreach (Button b in options.Children)
            {
                bool selected = Equals(b.Tag, useSecond);
                b.Background = selected ? Brushes.White : Brushes.Transparent;
                b.Foreground = selected ? Blue : Muted;
                b.FontWeight = selected ? FontWeights.SemiBold : FontWeights.Normal;
                b.BorderBrush = selected ? ColorOf("#D8E1F2") : Brushes.Transparent;
                b.BorderThickness = new Thickness(1);
            }
            UpdateVisibility();
        }
        foreach (string text in new[] { first, second })
        {
            var b = new Button { Content = text, Tag = text == second, Padding = new Thickness(0, 6, 0, 6), FontSize = 13 };
            b.Click += (_, _) => Select(text == second);
            options.Children.Add(b);
        }
        Select(alternate[mode]);
        Fields.Children.Add(new Border
        {
            Child = options,
            Background = ColorOf("#EDF1F8"),
            CornerRadius = new CornerRadius(9),
            Padding = new Thickness(3),
            Margin = new Thickness(0, 16, 0, 1)
        });
    }

    void Numeric(string key, string caption, int fallback, Panel? parent = null)
    {
        numericFields.Add(key);
        var (min, max) = EngineOptions.Bounds(key);
        var box = new TextBox
        {
            Text = Initial(key, fallback.ToString()),
            TextAlignment = TextAlignment.Center,
            Height = 34,
            BorderThickness = new Thickness(0),
            Padding = new Thickness(1),
            Background = Brushes.Transparent
        };
        AutomationProperties.SetName(box, caption);
        var panel = new DockPanel();
        void Bump(int delta)
        {
            decimal current = EngineOptions.TryNumber(key, box.Text, out var n) ? n : fallback;
            box.Text = Math.Clamp(current + delta, min, max).ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        foreach (int step in new[] { -1, 1 })
        {
            var b = new Button
            {
                Content = step < 0 ? "−" : "+",
                FontSize = 17,
                Width = parent == null ? 33 : 24,
                Foreground = Blue,
                Background = Brushes.Transparent,
                Padding = new Thickness(0)
            };
            AutomationProperties.SetName(b, (step < 0 ? "减少" : "增加") + caption);
            b.Click += (_, _) => Bump(step);
            Dock(panel, b, step < 0 ? System.Windows.Controls.Dock.Left : System.Windows.Controls.Dock.Right);
        }
        panel.Children.Add(box);
        box.PreviewKeyDown += (_, e) =>
        {
            if (e.Key is Key.Up or Key.Down) { Bump(e.Key == Key.Up ? 1 : -1); e.Handled = true; }
        };
        var frame = new Border { Background = ColorOf("#FBFCFE"), CornerRadius = new CornerRadius(7), BorderThickness = new Thickness(1), Child = panel };
        void Validate()
        {
            bool valid = EngineOptions.TryNumber(key, box.Text, out _);
            frame.BorderBrush = !valid ? Red : box.IsKeyboardFocused ? Blue : ColorOf("#D8DFEC");
            frame.ToolTip = valid ? null : max == 61 ? "请输入 1 至 61 之间的整数" : min == 1 ? "请输入正整数" : min == 0 ? "请输入非负数" : "请输入整数";
        }
        box.TextChanged += (_, _) => Validate();
        box.IsKeyboardFocusedChanged += (_, _) => Validate();
        Validate();
        if (key is "max-time" or "max-outcomes" or "max-solutions")
        {
            box.TextChanged += (_, _) => box.Foreground = box.Text == "0" ? Blue : Ink;
            var unlimited = new Button
            {
                Content = "∞",
                Padding = new Thickness(3, 0, 3, 0),
                Foreground = Blue,
                Background = Brushes.Transparent,
                ToolTip = "设为 0，不限" + (key == "max-time" ? "时间" : "数量")
            };
            unlimited.Click += (_, _) => box.Text = "0";
            AddParameter(key, caption, frame, () => box.Text, parent, unlimited);
            return;
        }
        if (key != "soups") { AddParameter(key, caption, frame, () => box.Text, parent); return; }
        var body = new StackPanel();
        body.Children.Add(frame);
        var presets = new UniformGrid { Rows = 1, Margin = new Thickness(-2, 6, -2, 0) };
        foreach (int value in new[] { 1024, 8192, 65536 })
        {
            var b = new Button { Content = value.ToString("N0"), FontSize = 12, Padding = new Thickness(0, 4, 0, 4), Margin = new Thickness(2, 0, 2, 0) };
            void Highlight() { bool selected = box.Text == value.ToString(); b.Foreground = selected ? Blue : Muted; b.Background = selected ? ColorOf("#DEE7FF") : ColorOf("#F2F5FA"); }
            b.Click += (_, _) => box.Text = value.ToString();
            box.TextChanged += (_, _) => Highlight();
            Highlight();
            presets.Children.Add(b);
        }
        body.Children.Add(presets);
        AddParameter(key, caption, body, () => box.Text);
    }

    void Threads()
    {
        int max = Environment.ProcessorCount;
        var slider = new Slider
        {
            Minimum = 1,
            Maximum = max,
            Value = int.Parse(Initial("threads", Math.Min(max, 4).ToString())),
            IsSnapToTickEnabled = true,
            TickFrequency = 1,
            SmallChange = 1,
            LargeChange = 1,
            IsMoveToPointEnabled = true,
            Height = 24,
            VerticalAlignment = VerticalAlignment.Center,
            AutoToolTipPlacement = AutoToolTipPlacement.TopLeft,
            IsEnabled = max > 1
        };
        var value = Label("", 13, Blue, true);
        void Changed() => value.Text = $"{slider.Value:0} / {max}";
        slider.ValueChanged += (_, _) => Changed();
        Changed();
        AddParameter("threads", "线程数", slider, () => ((int)slider.Value).ToString(), extra: value);
    }

    readonly bool[] fixedSeed = new bool[Names.Length];
    TextBox? seedBox;
    static string NewSeed() => Random.Shared.NextInt64(1, long.MaxValue).ToString();

    void Seed()
    {
        var row = new DockPanel();
        var seed = seedBox = new TextBox { Text = Initial("seed", NewSeed()), Height = 36 };
        AutomationProperties.SetName(seed, "随机种子");
        var shuffle = ActionButton("", "\uE8B1", () => seed.Text = NewSeed());
        shuffle.ToolTip = "生成新种子";
        AutomationProperties.SetName(shuffle, "生成新种子");
        shuffle.Foreground = Blue;
        shuffle.Background = Tint;
        shuffle.Margin = new Thickness(6, 0, 0, 0);
        shuffle.Padding = new Thickness(10, 0, 10, 0);
        Dock(row, shuffle, System.Windows.Controls.Dock.Right);
        row.Children.Add(seed);
        var auto = new CheckBox { Content = "每次运行自动生成", IsChecked = !fixedSeed[mode], Margin = new Thickness(0, 7, 0, 0) };
        void UpdateSeed()
        {
            fixedSeed[mode] = auto.IsChecked != true;
            seed.IsReadOnly = fixedSeed[mode] == false;
            shuffle.IsEnabled = fixedSeed[mode];
        }
        auto.Click += (_, _) => UpdateSeed();
        UpdateSeed();
        var panel = new StackPanel();
        panel.Children.Add(row);
        panel.Children.Add(auto);
        AddParameter("seed", "随机种子", panel, () => seed.Text);
    }

    void FilePicker(string key, string caption)
    {
        string path = Initial(key, "");
        var name = Label("", 13, Blue);
        name.Margin = new Thickness(8, 0, 0, 0);
        var content = new DockPanel();
        Dock(content, Glyph("\uE8E5"), System.Windows.Controls.Dock.Left);
        content.Children.Add(name);
        var button = new Button
        {
            Content = content,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            Height = 37,
            Padding = new Thickness(10, 5, 10, 5),
            AllowDrop = true,
            Background = Tint,
            Foreground = Blue
        };
        void Load(string file)
        {
            path = file;
            name.Text = file.Length == 0 ? "选择或拖入文件" : Path.GetFileName(file);
            button.ToolTip = file.Length == 0 ? "选择或拖入文件" : file;
        }
        button.Click += (_, _) =>
        {
            var dlg = new OpenFileDialog { Filter = key == "input" ? "图案和配置|*.cfg;*.rle;*.txt;*.lif;*.dr|全部文件|*.*" : "RLE 图案|*.rle|全部文件|*.*" };
            if (dlg.ShowDialog(this) == true) Load(dlg.FileName);
        };
        button.Drop += (_, e) =>
        {
            if (e.Data.GetData(DataFormats.FileDrop) is string[] files && files.Length == 1 && File.Exists(files[0])) Load(files[0]);
        };
        Load(path);
        Button? example = null;
        if (key != "catalysts" && File.Exists(Local("glider.rle")))
        {
            example = new Button { Content = "滑翔机示例", FontSize = 12, Foreground = Blue, Background = Brushes.Transparent, Padding = new Thickness(3, 1, 3, 1) };
            example.Click += (_, _) => Load(Local("glider.rle"));
        }
        AddParameter(key, caption, button, () => path, extra: example);
    }
}
