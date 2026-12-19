using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

public partial class Studio
{
    EventHandler? advance;
    Border Preview(Entry entry)
    {
        animation.Stop();
        if (advance != null) animation.Tick -= advance;
        var data = report!;
        var cells = entry.Cells();
        var panel = new DockPanel();
        var top = new DockPanel { Margin = new Thickness(0, 0, 0, 12) };
        var copy = ActionButton("复制 RLE", "\uE8C8");
        copy.FontSize = 12;
        copy.Padding = new Thickness(9, 6, 9, 6);
        copy.Background = Tint;
        copy.Foreground = Blue;
        Dock(top, copy, System.Windows.Controls.Dock.Right);
        top.Children.Add(Label("图案预览", 16, Ink, true));
        Dock(panel, top);
        var view = new CellView { GridLines = true, Ink = ColorOf("#6EE8CA"), Cells = cells };
        var canvas = new Border { CornerRadius = new CornerRadius(10), Background = ColorOf("#142442"), Child = view };
        view.Fit();
        var footer = new StackPanel();
        Dock(panel, footer, System.Windows.Controls.Dock.Bottom);
        var controls = new DockPanel { Margin = new Thickness(0, 10, 0, 13) };
        var counter = Label("", 12);
        var play = ActionButton("", "\uE768");
        bool playable = data.Lut.Length == 512 && data.Lut[0] == '0' && cells.Count is > 0 and <= 5000;
        int gen = 0;
        void Pause()
        {
            animation.Stop();
            play.Content = Glyph("\uE768");
            play.ToolTip = "播放";
        }
        void Redraw()
        {
            if (view.Cells.Count == 0 || view.Cells.Count > 5000 || gen >= 10000) Pause();
            counter.Text = $"第 {gen:N0} 代";
            counter.ToolTip = $"当前活细胞 {view.Cells.Count:N0}";
            if (view.Cells.Count == 0) counter.Text += " · 消亡";
            if (view.Cells.Any(p => Math.Abs(p.X - view.FocusX) > (view.Scale - 1) * .5 ||
                                  Math.Abs(p.Y - view.FocusY) > (view.Scale - 1) * .5)) view.Fit();
            view.InvalidateVisual();
        }
        void Step()
        {
            if (view.Cells.Count is 0 or > 5000 || gen >= 10000) { Pause(); return; }
            view.Cells = Patterns.Next(view.Cells, data.Lut);
            gen++;
            Redraw();
        }
        advance = (_, _) => Step();
        animation.Tick += advance;
        play.Click += (_, _) =>
        {
            if (animation.IsEnabled) { Pause(); return; }
            if (view.Cells.Count == 0 || view.Cells.Count > 5000 || gen >= 10000) return;
            play.Content = Glyph("\uE769");
            play.ToolTip = "暂停";
            animation.Start();
        };
        var step = ActionButton("", "\uE893", () => { Pause(); Step(); });
        var reset = ActionButton("", "\uE72C", () => { Pause(); view.Cells = cells; gen = 0; view.Fit(); Redraw(); });
        step.ToolTip = "下一代";
        reset.ToolTip = "回到初始图案";
        System.Windows.Automation.AutomationProperties.SetName(step, "下一代");
        System.Windows.Automation.AutomationProperties.SetName(play, "播放或暂停");
        System.Windows.Automation.AutomationProperties.SetName(reset, "回到初始图案");
        Pause();
        foreach (var b in new[] { reset, step, play })
        {
            b.Padding = new Thickness(9, 7, 9, 7);
            b.Margin = new Thickness(5, 0, 0, 0);
            b.IsEnabled = playable;
            Dock(controls, b, System.Windows.Controls.Dock.Right);
        }
        play.Background = Blue;
        play.Foreground = Brushes.White;
        controls.Children.Add(counter);
        footer.Children.Add(controls);
        footer.Children.Add(new Border { Height = 1, Background = Line, Margin = new Thickness(0, 0, 0, 12) });
        var title = Label(entry.Name, 17, Ink, true);
        footer.Children.Add(title);
        var code = Label(entry.Code, 13);
        code.ToolTip = entry.Code;
        code.FontFamily = new FontFamily("Consolas");
        code.Margin = new Thickness(0, 5, 0, 9);
        footer.Children.Add(code);
        int period = entry.Period;
        if (mode == 0 && entry.Code.Contains('_') && entry.Code.Length >= 3)
            period = entry.Category == "静物" ? 1 : Int(entry.Code.Split('_')[0][2..]);
        var line = Label($"初始 {cells.Count:N0} 个活细胞" + (period > 0 ? $"    ·    周期 {period}" : "") +
            (mode is 1 or 2 ? $"    ·    位移 ({entry.Dx}, {entry.Dy})" : ""), 12);
        line.TextWrapping = TextWrapping.Wrap;
        footer.Children.Add(line);
        panel.Children.Add(canvas);
        Redraw();
        if (!playable) counter.Text = cells.Count == 0 ? "无图案数据" : "静态预览";
        copy.IsEnabled = cells.Count > 0 || entry.Source != "";
        copy.ToolTip = "复制初始图案";
        copy.Click += (_, _) =>
        {
            try
            {
                Clipboard.SetText(entry.Source != "" ? entry.Source : Patterns.Rle(cells, data.Rule));
                copy.Content = WithIcon("已复制", "\uE73E");
            }
            catch (Exception ex) { MessageBox.Show(this, ex.Message); }
        };
        return Card(panel, 16);
    }
}
