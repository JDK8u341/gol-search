using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;

internal static class PagerTests
{
    public static void Run()
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { Exercise(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        if (error != null) throw new Exception("Pagination failed", error);
        Console.WriteLine("OK pagination");
    }

    static IEnumerable<DependencyObject> Descendants(DependencyObject element)
    {
        for (int i = 0; i < VisualTreeHelper.GetChildrenCount(element); i++)
        {
            var child = VisualTreeHelper.GetChild(element, i);
            yield return child;
            foreach (var nested in Descendants(child)) yield return nested;
        }
    }

    static void Pump(int ms)
    {
        var frame = new DispatcherFrame();
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(ms) };
        timer.Tick += (_, _) => { timer.Stop(); frame.Continue = false; };
        timer.Start();
        Dispatcher.PushFrame(frame);
    }

    static void Exercise()
    {
        var window = new Studio
        {
            ShowActivated = false, ShowInTaskbar = false, WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -20000, Top = -20000
        };
        try
        {
            window.Show();
            Pump(100);
            var controls = Descendants(window).OfType<Control>().ToArray();
            Control Find(string name) => controls.First(c => AutomationProperties.GetName(c) == name);
            var number = (TextBox)Find("页码");
            var next = (RepeatButton)Find("下一页");
            var prev = (RepeatButton)Find("上一页");
            void Expect(string page)
            {
                if (number.Text != page) throw new Exception($"Expected {page}, got {number.Text}");
            }
            void KeyEvent(Control control, Key key, RoutedEvent routed) =>
                control.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(control),
                    Environment.TickCount, key) { RoutedEvent = routed });
            void Jump(string page, Key key = Key.Enter)
            {
                number.Text = page;
                KeyEvent(number, key, Keyboard.KeyDownEvent);
            }
            Expect("1");
            Jump("18"); Expect("18");
            Jump("27", Key.Escape); Expect("18");
            Jump("abc"); Expect("18");
            Jump("5000"); Expect("33");
            if (next.IsEnabled) throw new Exception("Last page should disable next");
            Find("第一页").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent)); Expect("1");
            if (prev.IsEnabled) throw new Exception("First page should disable previous");
            Find("最后一页").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent)); Expect("33");
            Jump("10");
            foreach (var button in new[] { next, prev })
            {
                int start = int.Parse(number.Text);
                KeyEvent(button, Key.Space, Keyboard.KeyDownEvent);
                Pump(740);
                KeyEvent(button, Key.Space, Keyboard.KeyUpEvent);
                string stopped = number.Text;
                if ((int.Parse(stopped) - start) * (button == next ? 1 : -1) < 2)
                    throw new Exception("Hold did not repeat");
                Pump(240);
                Expect(stopped);
            }
            var search = controls.OfType<TextBox>().First(c => Equals(c.ToolTip, "搜索名称或 apgcode"));
            search.Text = "xq4_153";
            Expect("1");
            if (prev.IsEnabled || next.IsEnabled) throw new Exception("Single-page filter");
            search.Text = "no match";
            if (number.IsEnabled) throw new Exception("Empty filter");
        }
        finally { window.Close(); }
    }
}
