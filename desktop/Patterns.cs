using System.Numerics;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Media;

using Cells = System.Collections.Generic.HashSet<(int X, int Y)>;

internal static class Patterns
{
    public static readonly string Life = new(Enumerable.Range(0, 512).Select(i =>
    {
        int n = BitOperations.PopCount((uint)i & 255);
        return n == 3 || n == 2 && i >= 256 ? '1' : '0';
    }).ToArray());

    public static Cells Decode(string code)
    {
        Cells cells = [];
        if (!Regex.IsMatch(code, @"^x[spq]\d+_[0-9a-z]+$")) return cells;
        const string alphabet = "0123456789abcdefghijklmnopqrstuvwxyz";
        int x = 0, y = 0;
        for (int i = code.IndexOf('_') + 1; i < code.Length; i++)
        {
            int v = alphabet.IndexOf(code[i]);
            if (v == 35) { x = 0; y += 5; }
            else if (v == 34 && i + 1 < code.Length) x += 4 + alphabet.IndexOf(code[++i]);
            else if (v >= 32) x += v - 30;
            else
            {
                for (int b = 0; b < 5; b++) if ((v & (1 << b)) != 0) cells.Add((x, y + b));
                x++;
            }
            if (cells.Count > 50000) return [];
        }
        return cells;
    }

    public static Cells ReadRle(string text)
    {
        Cells cells = [];
        int x = 0, y = 0, n = 0;
        foreach (string line in text.Split('\n'))
        {
            if (line.TrimStart().StartsWith('#') || line.Contains('=')) continue;
            foreach (char ch in line)
            {
                if (char.IsWhiteSpace(ch)) continue;
                if (ch == '!') return cells;
                if (char.IsAsciiDigit(ch))
                {
                    n = n * 10 + ch - '0';
                    if (n > 1000000) return [];
                    continue;
                }
                int count = Math.Max(n, 1);
                if (ch == '$') { y += count; x = 0; }
                else if (ch == 'b' || ch == '.' || ch is >= 'C' and <= 'F') x += count;
                else if (ch == 'o' || ch is 'A' or 'B')
                {
                    if (cells.Count + count > 50000) return [];
                    for (int i = 0; i < count; i++) cells.Add((x++, y));
                }
                else return [];
                n = 0;
                if (x > 1000000 || y > 1000000) return [];
            }
        }
        return cells;
    }

    public static string Rle(Cells cells, string rule)
    {
        if (cells.Count == 0) return "";
        int left = cells.Min(p => p.X), top = cells.Min(p => p.Y);
        int width = cells.Max(p => p.X) - left + 1, height = cells.Max(p => p.Y) - top + 1;
        var s = new StringBuilder($"x = {width}, y = {height}, rule = {rule}\n");
        int y = top;
        void Put(int n, char v) { if (n > 1) s.Append(n); if (n > 0) s.Append(v); }
        foreach (var row in cells.OrderBy(p => p.Y).ThenBy(p => p.X).GroupBy(p => p.Y))
        {
            Put(row.Key - y, '$');
            y = row.Key;
            int x = left;
            foreach (var p in row) { Put(p.X - x, 'b'); s.Append('o'); x = p.X + 1; }
        }
        return s.Append('!').ToString();
    }

    // Bit order from golx::eval_lut, including the centre as bit 8.
    static readonly (int X, int Y)[] Offset = [(1, 1), (0, 1), (-1, 1), (1, 0), (-1, 0), (1, -1), (0, -1), (-1, -1), (0, 0)];
    public static Cells Next(Cells cells, string lut)
    {
        var masks = new Dictionary<(int, int), int>();
        foreach (var p in cells)
            for (int i = 0; i < 9; i++)
            {
                var k = (p.X - Offset[i].X, p.Y - Offset[i].Y);
                masks[k] = masks.GetValueOrDefault(k) | (1 << i);
            }
        return masks.Where(p => lut[p.Value] == '1').Select(p => p.Key).ToHashSet();
    }
}

internal sealed class CellView : FrameworkElement
{
    public HashSet<(int X, int Y)> Cells = [];
    public Brush Ink = Brushes.White;
    public bool GridLines;
    public double FocusX, FocusY, Scale;
    public void Fit()
    {
        if (Cells.Count == 0) return;
        int x = Cells.Min(p => p.X), y = Cells.Min(p => p.Y);
        int w = Cells.Max(p => p.X) - x + 1, h = Cells.Max(p => p.Y) - y + 1;
        FocusX = x + (w - 1) * .5;
        FocusY = y + (h - 1) * .5;
        Scale = GridLines ? Math.Max(8, Math.Max(w, h) + 4) : Math.Max(4, Math.Max(w, h));
    }
    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        if (w <= 0 || h <= 0 || Scale <= 0) return;
        double size = Math.Min(w, h) / Scale, gap = size > 5 ? Math.Max(1, size * .09) : 0;
        double left = w * .5 - (FocusX + .5) * size, top = h * .5 - (FocusY + .5) * size;
        dc.PushClip(new RectangleGeometry(new Rect(0, 0, w, h), 8, 8));
        if (GridLines && size >= 5)
        {
            var pen = new Pen(new SolidColorBrush(Color.FromArgb(32, 157, 192, 255)), 1);
            for (double x = left % size; x < w; x += size) dc.DrawLine(pen, new Point(x, 0), new Point(x, h));
            for (double y = top % size; y < h; y += size) dc.DrawLine(pen, new Point(0, y), new Point(w, y));
        }
        foreach (var p in Cells)
        {
            double x = left + size * p.X + gap * .5, y = top + size * p.Y + gap * .5;
            double r = (size - gap) * .14;
            dc.DrawRoundedRectangle(Ink, null, new Rect(x, y, size - gap, size - gap), r, r);
        }
        dc.Pop();
    }
}
