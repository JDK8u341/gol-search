using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;

public partial class Studio
{
    record Entry(string Code, long Count = 0, string Source = "", int Period = 0, int Dx = 0, int Dy = 0, bool Verified = false)
    {
        public string Category => Code.StartsWith("xs") ? "静物" : Code.StartsWith("xp") ? "振荡器" : Code.StartsWith("xq") ? "飞船" : "其他";
        public string Name => Code switch
        {
            "xs4_33" => "方块",
            "xs6_696" => "蜂巢",
            "xp2_7" => "闪烁器",
            "xq4_153" => "滑翔机",
            "xs7_2596" => "面包",
            "xs5_253" => "小船",
            "xs6_356" => "船形",
            "xs4_252" => "浴缸",
            _ => Category
        };
        public Brush Color => Category switch { "飞船" => Teal, "振荡器" => ColorOf("#8652CE"), _ => Blue };
        public HashSet<(int X, int Y)> Cells()
        {
            if (Source != "" && Patterns.ReadRle(Source) is { Count: > 0 } cells) return cells;
            return Patterns.Decode(Code);
        }
    }
    static string Field(string text, string key) =>
        Regex.Match(text, @"(?:^|[\s(])" + Regex.Escape(key) + @"=([^\s]+)").Groups[1].Value;
    static int Int(string s) => int.TryParse(s, out var n) ? n : 0;
    static string Pretty(string text) => long.TryParse(text, out var n) ? n.ToString("N0") : text;

    void Display(Report data)
    {
        report = data;
        Results.Children.Clear();
        Save.Visibility = Details.Visibility = Visibility.Visible;
        string seconds = $"{data.Seconds:N2} 秒";
        SetState(data.Interrupted ? "已停止" : data.Sample ? "示例" : mode == 6 ? "已检测" : "已完成",
            data.Rule + "    ·    " + seconds, data.Sample ? Blue : Teal);
        using var doc = JsonDocument.Parse(data.Json ?? "{}");
        var root = doc.RootElement;
        switch (mode)
        {
            case 0:
                var items = root.GetProperty("census").EnumerateObject()
                    .Select(p => new Entry(p.Name, p.Value.GetInt64())).OrderByDescending(x => x.Count).ToList();
                long total = root.GetProperty("total_objects").GetInt64();
                string samples = root.GetProperty("soups").GetInt64().ToString("N0");
                Status.Text = $"{data.Rule}    ·    {root.GetProperty("sym")}    ·    {samples} 个样本    ·    种子 {root.GetProperty("seed")}";
                Status.ToolTip = Status.Text;
                Summary(("对象总数", $"{total:N0}", "\uECA5"), ("对象种类", $"{items.Count:N0}", "\uE80A"),
                    ("样本 / 秒", $"{root.GetProperty("soups_per_sec").GetDouble():N0}", "\uE9D9"),
                    ("引擎耗时", $"{root.GetProperty("elapsed_sec").GetDouble():N3} s", "\uE917"));
                Browse(items, total);
                break;
            case 1 or 2:
                var records = root.EnumerateArray().Select(x => new Entry(x.GetProperty("apgcode").GetString() ?? "-",
                    Source: x.GetProperty("rle").GetString() ?? "", Period: x.GetProperty("period").GetInt32(),
                    Dx: x.GetProperty("dx").GetInt32(), Dy: x.GetProperty("dy").GetInt32(), Verified: x.GetProperty("verified").GetBoolean())).ToList();
                Summary(("搜索结果", records.Count.ToString("N0"), "\uE8D4"), ("通过验证", records.Count(x => x.Verified).ToString("N0"), "\uE73E"),
                    ("搜索节点", Pretty(Field(data.Text, "nodes")), "\uE8FD"), ("引擎耗时", Field(data.Text, "elapsed"), "\uE917"));
                if (records.Count > 0) Browse(records, 0);
                else Body(Card(Label(data.Interrupted ? "停止时尚未找到结果。" : "在本次搜索范围内没有找到结果，可尝试增大限时或调整参数。", 14)));
                break;
            case 3:
                var result = new Entry(Field(data.Text, "apgcode"), Source: data.Source, Period: Int(Field(data.Text, "period")),
                    Dx: Int(Field(data.Text, "dx")), Dy: Int(Field(data.Text, "dy")), Verified: true);
                Summary(("周期", result.Period.ToString(), "\uE895"), ("水平位移", result.Dx.ToString(), "\uE7A8"),
                    ("垂直位移", result.Dy.ToString(), "\uE7CB"), ("初始活细胞", Field(data.Text, "pop"), "\uECA5"));
                Body(Preview(result));
                break;
            case 4 or 6: RuleReport(root); break;
            case 5: Bench(data.Text); break;
        }
    }

    void Summary(params (string Label, string Value, string Icon)[] values)
    {
        var panel = new UniformGrid { Rows = 1 };
        int i = 0;
        foreach (var (caption, value, icon) in values)
        {
            var content = new StackPanel { Margin = new Thickness(15, 0, 5, 0) };
            var heading = WithIcon(caption, icon);
            TextElementStyle(heading);
            content.Children.Add(heading);
            var num = Label(value, 24, Ink, true);
            num.FontFamily = new FontFamily("Segoe UI");
            num.ToolTip = value;
            num.Margin = new Thickness(0, 5, 0, 0);
            content.Children.Add(new Viewbox { Child = num, Height = 37, StretchDirection = StretchDirection.DownOnly, HorizontalAlignment = HorizontalAlignment.Left });
            panel.Children.Add(new Border { Child = content, BorderBrush = Line, BorderThickness = new Thickness(i++ == 0 ? 0 : 1, 0, 0, 0) });
        }
        static void TextElementStyle(StackPanel heading)
        {
            ((TextBlock)heading.Children[0]).Foreground = Blue;
            ((TextBlock)heading.Children[1]).Foreground = Muted;
            ((TextBlock)heading.Children[1]).FontSize = 13;
        }
        var card = Card(panel, 14);
        card.VerticalAlignment = VerticalAlignment.Top;
        Results.Children.Add(card);
    }
    void Body(FrameworkElement item)
    {
        item.Margin = new Thickness(0, 100, 0, 0);
        Results.Children.Add(item);
    }

    static Grid Columns(params double[] sizes)
    {
        var grid = new Grid();
        foreach (var w in sizes)
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = w > 0 ? new GridLength(w) : new GridLength(-w, GridUnitType.Star) });
        return grid;
    }
    static void At(Grid grid, UIElement item, int index)
    {
        Grid.SetColumn(item, index);
        grid.Children.Add(item);
    }

    void Browse(List<Entry> entries, long total)
    {
        bool census = mode == 0;
        var grid = Columns(-1.6, 14, -1);
        grid.ColumnDefinitions[2].MinWidth = 246;
        var left = new DockPanel();
        At(grid, Card(left, 16), 0);
        var right = new Grid();
        At(grid, right, 2);
        Body(grid);
        Entry[] filtered = [];
        const int perPage = 7;
        string filter = "全部";
        var top = new DockPanel { Margin = new Thickness(0, 0, 0, 11) };
        var search = new TextBox { Width = 133, Height = 32, FontSize = 12, Padding = new Thickness(7, 4, 7, 4), ToolTip = "搜索名称或 apgcode" };
        var box = new Grid();
        box.Children.Add(search);
        var hint = Label("搜索名称或编码", 12);
        hint.Margin = new Thickness(9, 0, 0, 0);
        hint.IsHitTestVisible = false;
        box.Children.Add(hint);
        Dock(top, box, System.Windows.Controls.Dock.Right);
        top.Children.Add(Label(census ? "对象分布" : "搜索结果", 17, Ink, true));
        Dock(left, top);
        var cats = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 12) };
        if (census) Dock(left, cats);
        var pager = new Pager((Style)Resources["ButtonBaseStyle"]);
        Dock(left, pager, System.Windows.Controls.Dock.Bottom);
        var list = new StackPanel();
        var viewport = new ScrollViewer { Content = list, VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
        left.Children.Add(viewport);
        var activeRow = entries.FirstOrDefault(x => x.Code == "xq4_153") ?? entries.FirstOrDefault();
        foreach (string cat in new[] { "全部", "静物", "振荡器", "飞船", "其他" })
        {
            if (cat != "全部" && !entries.Any(x => x.Category == cat)) continue;
            var b = new Button { Content = cat, FontSize = 12, Padding = new Thickness(9, 5, 9, 5), Margin = new Thickness(0, 0, 2, 0) };
            b.Click += (_, _) => { filter = cat; RefreshFilter(); };
            cats.Children.Add(b);
        }
        void RefreshFilter()
        {
            animation.Stop();
            hint.Visibility = search.Text.Length == 0 ? Visibility.Visible : Visibility.Hidden;
            foreach (Button b in cats.Children)
            {
                b.Foreground = b.Content.ToString() == filter ? Blue : Muted;
                b.Background = b.Content.ToString() == filter ? Tint : Brushes.Transparent;
            }
            string query = search.Text.Trim();
            filtered = entries.Where(x => (filter == "全部" || x.Category == filter)
                && (x.Name.Contains(query) || x.Code.Contains(query, StringComparison.OrdinalIgnoreCase))).ToArray();
            pager.Reset(filtered.Length, perPage);
            DrawPage();
        }
        void DrawPage()
        {
            viewport.ScrollToTop();
            Draw();
        }
        void Draw()
        {
            var rows = filtered.Skip((pager.Current - 1) * perPage).Take(perPage).ToArray();
            if (!rows.Contains(activeRow)) activeRow = rows.FirstOrDefault();
            list.Children.Clear();
            right.Children.Clear();
            if (activeRow == null)
            {
                list.Children.Add(Label("没有匹配的对象。"));
                right.Children.Add(Card(Label("暂无图案")));
                return;
            }
            right.Children.Add(Preview(activeRow));
            foreach (var entry in rows)
            {
                var row = Columns(38, -1.45, -1, 65);
                row.Height = 43;
                var thumb = new CellView { Cells = entry.Cells(), Ink = entry.Color, Width = 26, Height = 26 };
                thumb.Fit();
                At(row, thumb, 0);
                var words = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(4, 0, 5, 0) };
                words.Children.Add(Label(entry.Name, 13, Ink, true));
                var code = Label(entry.Code, 11);
                code.FontFamily = new FontFamily("Consolas");
                words.Children.Add(code);
                At(row, words, 1);
                if (census)
                {
                    var track = new ProgressBar
                    {
                        Value = 100d * entry.Count / Math.Max(1, filtered[0].Count),
                        Foreground = entry.Color,
                        Height = 6,
                        VerticalAlignment = VerticalAlignment.Center
                    };
                    At(row, track, 2);
                    var numbers = new StackPanel { HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Center };
                    numbers.Children.Add(Label(entry.Count.ToString("N0"), 13, Ink, true));
                    double share = entry.Count / (double)Math.Max(1, total);
                    numbers.Children.Add(Label(share is > 0 and < .001 ? "<0.1%" : share.ToString("0.0%"), 11));
                    At(row, numbers, 3);
                }
                else
                {
                    At(row, Label(entry.Period == 0 ? "—" : "P" + entry.Period), 2);
                    At(row, Label(entry.Verified ? "已验证" : "未验证", 12, entry.Verified ? Teal : Muted), 3);
                }
                var button = new Button
                {
                    Content = row,
                    Padding = new Thickness(3, 1, 9, 1),
                    Background = entry == activeRow ? Tint : Brushes.Transparent,
                    HorizontalContentAlignment = HorizontalAlignment.Stretch,
                    ToolTip = entry.Code
                };
                button.Click += (_, _) => { activeRow = entry; Draw(); };
                list.Children.Add(button);
            }
        }
        pager.Changed += DrawPage;
        search.TextChanged += (_, _) => RefreshFilter();
        RefreshFilter();
    }
}
