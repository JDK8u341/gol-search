using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

public partial class Studio
{
    string phase = "", lut = "";
    long done, nodes;
    readonly List<string> captured = [];
    double searchStart;
    readonly List<(double Time, long Value)> points = [];
    readonly ProgressBar live = new() { Height = 12, Margin = new Thickness(0, 15, 0, 12) };
    readonly TextBlock liveTitle = Label("", 18, Ink, true), liveDetail = Label("", 14), liveP = Label("", 24, Blue, true);
    readonly TextBlock liveRate = Label("", 14, Muted, true);
    readonly HistoryGraph graph = new() { Height = 180, Margin = new Thickness(0, 5, 0, 0) };

    decimal Number(string key) => inputs.TryGetValue(key, out var box) && box.Enabled && EngineOptions.TryNumber(key, box.Text, out var n) ? n : 0;
    void StartProgress()
    {
        phase = mode switch { 0 => "soups", 1 or 2 => "search", 3 => "verify", 5 => "batches", _ => "rule" };
        done = nodes = 0;
        searchStart = -1;
        lut = "";
        points.Clear();
        points.Add((0, 0));
        Results.Children.Clear();
        Meter.Visibility = phase == "search" ? Visibility.Visible : Visibility.Collapsed;
        SetState("运行中", "正在启动本地引擎…");
        var panel = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        foreach (var item in new FrameworkElement[] { liveTitle, liveDetail, liveP, live, liveRate, graph })
            if (item.Parent is Panel parent) parent.Children.Remove(item);
        var header = new DockPanel();
        Dock(header, liveP, System.Windows.Controls.Dock.Right);
        header.Children.Add(liveTitle);
        panel.Children.Add(header);
        panel.Children.Add(live);
        panel.Children.Add(liveDetail);
        liveRate.Margin = new Thickness(0, 44, 0, 18);
        panel.Children.Add(liveRate);
        panel.Children.Add(graph);
        Results.Children.Add(Card(panel, 32));
        timer.Restart();
        clock.Start();
        RefreshMeter();
    }

    async Task<string> ReadEvents(StreamReader reader)
    {
        var errors = new StringBuilder();
        while (await reader.ReadLineAsync() is { } line)
        {
            if (line.StartsWith("@lut ") && line.Length == 517) { lut = line[5..]; continue; }
            if (line.StartsWith("@record "))
            {
                // A forced stop can truncate the final pipe write.
                try
                {
                    var json = line[8..];
                    using var record = System.Text.Json.JsonDocument.Parse(json);
                    captured.Add(json);
                }
                catch (System.Text.Json.JsonException) { }
                continue;
            }
            var values = line.Split(' ');
            if (values.Length == 4 && values[0] == "@golx" && long.TryParse(values[2], out var count)
                && long.TryParse(values[3], out var explored))
            {
                double t = timer.Elapsed.TotalSeconds;
                if (phase != values[1])
                {
                    phase = values[1];
                    points.Clear();
                    points.Add((t, 0));
                }
                done = count;
                nodes = explored;
                if (phase == "search" && searchStart < 0) searchStart = t;
                points.Add((t, phase == "search" ? nodes : done));
                if (points.Count > 500)
                    for (int i = 399; i > 0; i -= 2) points.RemoveAt(i);
                RefreshMeter();
            }
            else errors.AppendLine(line);
        }
        return errors.ToString();
    }

    void RefreshMeter()
    {
        double t = timer.Elapsed.TotalSeconds;
        decimal total = phase switch
        {
            "soups" => Number("soups"),
            "search" => Number(mode == 1 ? "max-solutions" : "max-outcomes"),
            "verify" => Number("period") > 0 ? Number("period") : Number("max-gen"),
            "batches" => decimal.Ceiling(Number("soups") / 8),
            "sparse" => Math.Max(512, Number("gens")),
            _ => 3
        };
        var (unit, caption) = phase switch
        {
            "soups" => ("样本", "样本处理进度"),
            "search" => ("节点", "已找到的结果 / 目标上限"),
            "verify" => ("代", Number("period") > 0 ? "周期验证进度" : "已检测代数 / 代数上限"),
            "batches" => ("批", "1 / 2   批处理网格"),
            "sparse" => ("代", "2 / 2   稀疏网格"),
            _ => ("步", "规则编译与分析")
        };
        double rate = (phase == "search" ? nodes : done) / Math.Max(.001, t - points[0].Time);
        double pct = Math.Clamp(100d * done / (double)Math.Max(1, total), 0, 100);
        string fraction = $"{done:N0} / {total:N0} " + (phase == "search" ? "项" : unit);
        Busy.Value = pct;
        Unit.Text = caption;
        Count.Text = fraction;
        Percent.Text = $"{Math.Floor(pct * 10) / 10:0.#}%";
        liveTitle.Text = caption;
        liveP.Text = Percent.Text;
        live.Value = pct;
        liveDetail.Text = fraction;
        Busy.Visibility = live.Visibility = Visibility.Visible;
        if (phase == "search")
        {
            double elapsed = searchStart < 0 ? 0 : Math.Max(0, t - searchStart);
            double limit = (double)Number("max-time");
            if (total == 0)
            {
                fraction = $"{done:N0} 项";
                Busy.Visibility = Visibility.Collapsed;
                Unit.Text = "已找到的结果";
                Percent.Text = "无上限";
                Count.Text = fraction;
            }
            liveTitle.Text = limit == 0 ? "搜索用时" : "搜索限时用量";
            if (limit == 0) live.Visibility = Visibility.Collapsed;
            else live.Value = Math.Min(100, 100 * elapsed / limit);
            liveP.Text = limit == 0 ? $"{elapsed:N1} 秒 · 不限时" : $"{elapsed:N2} / {limit} 秒";
            liveDetail.Text = $"已探索 {nodes:N0} 个节点     ·     已找到 {fraction}";
        }
        else if (phase == "soups" && rate > 0 && done < total)
            liveDetail.Text += $"     ·     预计剩余 {(double)(total - done) / rate:N1} 秒";
        Status.Text = $"{(On("header-rule") ? "沿用文件规则" : inputs["rule"].Text)}    ·    已用时 {t:N1} 秒";
        liveRate.Text = $"累计{unit}数    ·    平均 {rate:N0} {unit} / 秒";
        graph.History = points;
        graph.Duration = t;
        graph.InvalidateVisual();
    }

    sealed class HistoryGraph : FrameworkElement
    {
        public List<(double Time, long Value)> History = [];
        public double Duration;
        protected override void OnRender(DrawingContext dc)
        {
            if (History.Count == 0 || ActualWidth < 160) return;
            const int left = 85;
            double width = ActualWidth - left - 24, height = ActualHeight - 40;
            double start = History[0].Time, span = Math.Max(Duration - start, .001);
            var max = Math.Max(1, History[^1].Value);
            var gridPen = new Pen(Line, 1);
            var pen = new Pen(Blue, 2.3) { LineJoin = PenLineJoin.Round };
            void Caption(string text, double x, double y, bool right = false)
            {
                var ft = new FormattedText(text, System.Globalization.CultureInfo.CurrentCulture, FlowDirection.LeftToRight,
                    new Typeface("Segoe UI"), 12, Muted, VisualTreeHelper.GetDpi(this).PixelsPerDip);
                dc.DrawText(ft, new Point(x - ft.Width * (right ? 1 : .5), y - ft.Height / 2));
            }
            for (int i = 0; i <= 4; i++)
            {
                double y = 10 + height * (1 - i / 4d);
                dc.DrawLine(gridPen, new Point(left, y), new Point(left + width, y));
                Caption((max * (i / 4d)).ToString("N0"), left - 12, y, true);
                Caption($"{span * i / 4:0.0}s", left + width * i / 4, y: height + 30);
            }
            var plot = new StreamGeometry();
            var end = new Point(left, 10 + height);
            using (var ctx = plot.Open())
            {
                ctx.BeginFigure(end, true, false);
                foreach (var p in History)
                {
                    end = new Point(left + (p.Time - start) / span * width, 10 + height * (1 - (double)p.Value / max));
                    ctx.LineTo(end, true, true);
                }
                ctx.LineTo(new Point(left + width, end.Y), true, true);
                ctx.LineTo(new Point(left + width, 10 + height), false, false);
            }
            dc.DrawGeometry(new LinearGradientBrush(Color.FromArgb(60, 61, 99, 230), Color.FromArgb(4, 61, 99, 230), 90), pen, plot);
            dc.DrawEllipse(Blue, new Pen(Brushes.White, 2), end, 5, 5);
        }
    }
}
