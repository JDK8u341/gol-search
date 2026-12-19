# Render the same five-cell glider at each Windows icon size.
Add-Type -AssemblyName PresentationCore,WindowsBase
function New-GliderImage([int]$size) {
    $visual = [Windows.Media.DrawingVisual]::new()
    $dc = $visual.RenderOpen()
    $dc.PushTransform([Windows.Media.ScaleTransform]::new($size/64.0,$size/64.0))
    $bg = [Windows.Media.LinearGradientBrush]::new([Windows.Media.ColorConverter]::ConvertFromString('#5688FF'),[Windows.Media.ColorConverter]::ConvertFromString('#3036BA'),65)
    $dc.DrawRoundedRectangle($bg,$null,[Windows.Rect]::new(1,1,62,62),15,15)
    $dc.DrawRoundedRectangle([Windows.Media.SolidColorBrush]::new([Windows.Media.ColorConverter]::ConvertFromString('#89FFDA')),$null,[Windows.Rect]::new(26,12,12,12),3,3)
    foreach($pos in @(@(40,26),@(12,40),@(26,40),@(40,40))) {
        $dc.DrawRoundedRectangle([Windows.Media.Brushes]::White,$null,[Windows.Rect]::new($pos[0],$pos[1],12,12),3,3)
    }
    $dc.Pop()
    $dc.Close()
    $bmp = [Windows.Media.Imaging.RenderTargetBitmap]::new($size,$size,96,96,[Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($visual)
    $png = [Windows.Media.Imaging.PngBitmapEncoder]::new()
    $png.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $stream = [IO.MemoryStream]::new()
    $png.Save($stream)
    return ,$stream.ToArray()
}
$sizes = @(16,20,24,32,40,48,64,96,128,256)
$writer = [IO.BinaryWriter]::new([IO.File]::Create("$PSScriptRoot/Gol.ico"))
$writer.Write([uint16]0)
$writer.Write([uint16]1)
$writer.Write([uint16]$sizes.Count)
$offset = 6+16*$sizes.Count
$images = @{}
foreach ($s in $sizes) {
    $images[$s] = New-GliderImage $s
    $writer.Write([byte]($s%256))
    $writer.Write([byte]($s%256))
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]32)
    $writer.Write([int]$images[$s].Length)
    $writer.Write([int]$offset)
    $offset += $images[$s].Length
}
foreach ($s in $sizes) { $writer.Write([byte[]]$images[$s]) }
$writer.Dispose()
