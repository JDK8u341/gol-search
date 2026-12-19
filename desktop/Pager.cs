using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;

public partial class Studio
{
    internal static int ResolvePage(string text, int current, int last) =>
        long.TryParse(text, out long requested) ? (int)Math.Clamp(requested, 1, last) : current;

    sealed class Pager : DockPanel
    {
        readonly TextBlock count = Label("", 12);
        readonly TextBlock total = Label("", 12);
        readonly TextBox number = new()
        {
            Width = 46, Height = 30, Padding = new Thickness(2), Margin = new Thickness(5, 0, 5, 0),
            TextAlignment = TextAlignment.Center, FontSize = 13, ToolTip = "输入页码后按回车跳转，Esc 取消"
        };
        readonly ButtonBase first, previous, next, end;
        int last = 1;
        public int Current { get; private set; } = 1;
        public event Action? Changed;

        public Pager(Style style)
        {
            Margin = new Thickness(0, 10, 0, 0);
            var controls = new StackPanel { Orientation = Orientation.Horizontal };
            SetDock(controls, System.Windows.Controls.Dock.Right);
            Children.Add(controls);
            Children.Add(count);

            ButtonBase Arrow(string name, string path, Func<int> target, bool repeat = false)
            {
                ButtonBase button = repeat
                    ? new RepeatButton { Delay = 340, Interval = 85 }
                    : new Button();
                button.Style = style;
                button.HorizontalContentAlignment = HorizontalAlignment.Center;
                button.Content = new System.Windows.Shapes.Path
                {
                    Data = Geometry.Parse(path), Stroke = Ink, StrokeThickness = 1.6,
                    StrokeLineJoin = PenLineJoin.Round, StrokeStartLineCap = PenLineCap.Round,
                    StrokeEndLineCap = PenLineCap.Round
                };
                button.Width = button.Height = 30;
                button.Padding = new Thickness(0);
                button.Margin = new Thickness(1, 0, 1, 0);
                button.ToolTip = repeat ? name + "（长按连续翻页）" : name;
                AutomationProperties.SetName(button, name);
                button.Click += (_, _) => Go(target());
                controls.Children.Add(button);
                return button;
            }

            first = Arrow("第一页", "M0,0 V10 M10,0 L5,5 L10,10", () => 1);
            previous = Arrow("上一页", "M5,0 L0,5 L5,10", () => Current - 1, true);
            AutomationProperties.SetName(number, "页码");
            number.PreviewMouseLeftButtonDown += (_, e) =>
            {
                if (number.IsKeyboardFocusWithin) return;
                e.Handled = true;
                number.Focus();
            };
            number.GotKeyboardFocus += (_, _) => number.SelectAll();
            number.KeyDown += (_, e) =>
            {
                if (e.Key is not (Key.Enter or Key.Escape)) return;
                e.Handled = true;
                Go(e.Key == Key.Enter ? ResolvePage(number.Text, Current, last) : Current);
                number.SelectAll();
            };
            number.LostKeyboardFocus += (_, e) =>
            {
                // A navigation button should perform exactly one action.
                Go(e.NewFocus is ButtonBase ? Current : ResolvePage(number.Text, Current, last));
            };
            controls.Children.Add(number);
            total.Margin = new Thickness(0, 0, 6, 0);
            controls.Children.Add(total);
            next = Arrow("下一页", "M0,0 L5,5 L0,10", () => Current + 1, true);
            end = Arrow("最后一页", "M10,0 V10 M0,0 L5,5 L0,10", () => last);
        }

        public void Reset(int items, int pageSize)
        {
            last = Math.Max(1, (int)Math.Ceiling(items / (double)pageSize));
            count.Text = $"共 {items:N0} 项";
            count.ToolTip = count.Text;
            total.Text = $"/ {last} 页";
            number.Width = Math.Max(46, 15 + last.ToString().Length * 9);
            number.IsEnabled = items > 0;
            Current = 1;
            Update();
        }

        void Go(int target)
        {
            int old = Current;
            Current = Math.Clamp(target, 1, last);
            Update();
            if (old != Current) Changed?.Invoke();
        }

        void Update()
        {
            number.Text = Current.ToString();
            first.IsEnabled = previous.IsEnabled = Current > 1;
            end.IsEnabled = next.IsEnabled = Current < last;
        }
    }
}
