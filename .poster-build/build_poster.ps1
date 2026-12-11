param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [switch]$HelpersOnly
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

# PowerPoint and Office constants.
$ppLayoutBlank = 12
$ppSaveAsOpenXMLPresentation = 24
$ppSaveAsPDF = 32
$msoFalse = 0
$msoTrue = -1
$msoTextOrientationHorizontal = 1
$msoShapeRectangle = 1
$msoShapeRoundedRectangle = 5
$msoShapeOval = 9
$msoAnchorTop = 1
$msoAnchorMiddle = 3
$ppAlignLeft = 1
$ppAlignCenter = 2
$ppAlignRight = 3

function MmToPt([double]$mm) { return [single]($mm / 25.4 * 72.0) }
function Rgb([int]$r, [int]$g, [int]$b) { return [int]($r + 256 * $g + 65536 * $b) }

$C = @{
    Navy = Rgb 23 50 77
    Navy2 = Rgb 41 72 102
    Blue = Rgb 0 114 178
    BlueLight = Rgb 228 242 250
    Orange = Rgb 213 94 0
    OrangeLight = Rgb 252 237 227
    Purple = Rgb 204 121 167
    PurpleLight = Rgb 249 235 244
    Gray = Rgb 105 112 120
    Gray2 = Rgb 150 158 166
    LightGray = Rgb 234 238 242
    LighterGray = Rgb 247 249 251
    Dark = Rgb 32 38 44
    White = Rgb 255 255 255
    Gold = Rgb 230 159 0
    Green = Rgb 0 158 115
}

$slideWidthPt = MmToPt 1188
$slideHeightPt = MmToPt 840
$tileW = 297.0
$tileH = 210.0

$buildDir = $PSScriptRoot
$outputDir = Join-Path $ProjectRoot 'output\poster'
$screenshotPath = (Resolve-Path (Join-Path $ProjectRoot 'poster_assets\SMACv2_Screenshot.png')).Path
$winCurveCsvPath = (Resolve-Path (Join-Path $ProjectRoot 'tmp\poster_data\qfix_paper_5v5_terran_winrate.csv')).Path
$returnCurveCsvPath = (Resolve-Path (Join-Path $ProjectRoot 'tmp\poster_data\qfix_paper_5v5_terran_return.csv')).Path
$draftPptx = Join-Path $buildDir 'poster-draft.pptx'
$finalPptx = Join-Path $outputDir 'Eric_Chen_CS5180_MARL_Poster.pptx'
$fullPdf = Join-Path $outputDir 'Eric_Chen_CS5180_MARL_Poster_full_size.pdf'
$previewPng = Join-Path $outputDir 'Eric_Chen_CS5180_MARL_Poster_preview.png'
$auditJson = Join-Path $outputDir 'poster_powerpoint_audit.json'

$v1Metrics = (Resolve-Path (Join-Path $ProjectRoot 'checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1\metrics.jsonl')).Path
$v2Metrics = (Resolve-Path (Join-Path $ProjectRoot 'checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1_popart\metrics.jsonl')).Path
$v3Metrics = (Resolve-Path (Join-Path $ProjectRoot 'checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_transitions3200_adamrescale0_seed1\metrics.jsonl')).Path

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

function Add-TextBox {
    param(
        $Slide,
        [double]$LeftMm,
        [double]$TopMm,
        [double]$WidthMm,
        [double]$HeightMm,
        [string]$Text,
        [double]$FontSize,
        [int]$Color,
        [int]$Alignment = 1,
        [bool]$Bold = $false,
        [bool]$Italic = $false,
        [string]$Name = 'Text',
        [string]$AltText = '',
        [int]$VerticalAnchor = 1,
        [double]$MarginMm = 0.8
    )

    $shape = $Slide.Shapes.AddTextBox(
        $msoTextOrientationHorizontal,
        (MmToPt $LeftMm),
        (MmToPt $TopMm),
        (MmToPt $WidthMm),
        (MmToPt $HeightMm)
    )
    $shape.Name = $Name
    $shape.Title = $Name
    $shape.AlternativeText = $AltText
    $tf = $shape.TextFrame2
    $tf.WordWrap = $msoTrue
    $tf.AutoSize = 0
    $shape.TextFrame.WordWrap = $msoTrue
    $shape.TextFrame.AutoSize = 0
    $tf.MarginLeft = MmToPt $MarginMm
    $tf.MarginRight = MmToPt $MarginMm
    $tf.MarginTop = MmToPt $MarginMm
    $tf.MarginBottom = MmToPt $MarginMm
    $tf.VerticalAnchor = $VerticalAnchor
    $range = $tf.TextRange
    $range.Text = $Text.Replace('`n', "`r`n")
    $range.Font.Name = 'Arial'
    $range.Font.NameAscii = 'Arial'
    $range.Font.NameFarEast = 'Arial'
    $range.Font.NameComplexScript = 'Arial'
    $range.Font.NameOther = 'Arial'
    $range.Font.Size = [single]$FontSize
    $range.Font.Bold = $(if ($Bold) { $msoTrue } else { $msoFalse })
    $range.Font.Italic = $(if ($Italic) { $msoTrue } else { $msoFalse })
    $range.Font.Fill.ForeColor.RGB = $Color
    $range.LanguageID = 1033
    $range.ParagraphFormat.Alignment = $Alignment
    $range.ParagraphFormat.SpaceAfter = 0
    $range.ParagraphFormat.SpaceBefore = 0
    # PowerPoint's legacy TextFrame can resize a freshly populated text box.
    # Reapply the requested geometry after the text is assigned.
    $shape.Left = MmToPt $LeftMm
    $shape.Top = MmToPt $TopMm
    $shape.Width = MmToPt $WidthMm
    $shape.Height = MmToPt $HeightMm
    return $shape
}

function Add-Rect {
    param(
        $Slide,
        [double]$LeftMm,
        [double]$TopMm,
        [double]$WidthMm,
        [double]$HeightMm,
        [int]$FillColor,
        [int]$LineColor,
        [double]$LineWeight = 0.0,
        [double]$Transparency = 0.0,
        [bool]$Rounded = $false,
        [string]$Name = 'Rectangle',
        [string]$AltText = ''
    )
    $type = $(if ($Rounded) { $msoShapeRoundedRectangle } else { $msoShapeRectangle })
    $shape = $Slide.Shapes.AddShape($type, (MmToPt $LeftMm), (MmToPt $TopMm), (MmToPt $WidthMm), (MmToPt $HeightMm))
    $shape.Name = $Name
    $shape.Title = $Name
    $shape.AlternativeText = $AltText
    $shape.Fill.ForeColor.RGB = $FillColor
    $shape.Fill.Transparency = [single]$Transparency
    if ($LineWeight -le 0) {
        $shape.Line.Visible = $msoFalse
    }
    else {
        $shape.Line.Visible = $msoTrue
        $shape.Line.ForeColor.RGB = $LineColor
        $shape.Line.Weight = [single]$LineWeight
    }
    return $shape
}

function Add-LineMm {
    param(
        $Slide,
        [double]$X1,
        [double]$Y1,
        [double]$X2,
        [double]$Y2,
        [int]$Color,
        [double]$Weight = 1.5,
        [bool]$Dashed = $false,
        [bool]$Arrow = $false,
        [string]$Name = 'Line'
    )
    $line = $Slide.Shapes.AddLine((MmToPt $X1), (MmToPt $Y1), (MmToPt $X2), (MmToPt $Y2))
    $line.Name = $Name
    $line.Line.ForeColor.RGB = $Color
    $line.Line.Weight = [single]$Weight
    if ($Dashed) { $line.Line.DashStyle = 4 }
    if ($Arrow) { $line.Line.EndArrowheadStyle = 3 }
    return $line
}

function Add-CircleLabel {
    param($Slide, [double]$CenterX, [double]$CenterY, [double]$Diameter, [int]$Fill, [string]$Text, [double]$FontSize, [string]$Name)
    $s = $Slide.Shapes.AddShape($msoShapeOval, (MmToPt ($CenterX - $Diameter / 2)), (MmToPt ($CenterY - $Diameter / 2)), (MmToPt $Diameter), (MmToPt $Diameter))
    $s.Name = $Name
    $s.Fill.ForeColor.RGB = $Fill
    $s.Line.Visible = $msoFalse
    $s.TextFrame2.VerticalAnchor = $msoAnchorMiddle
    $s.TextFrame2.TextRange.Text = $Text
    $s.TextFrame2.TextRange.Font.Name = 'Arial'
    $s.TextFrame2.TextRange.Font.Size = [single]$FontSize
    $s.TextFrame2.TextRange.Font.Bold = $msoTrue
    $s.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $C.White
    $s.TextFrame2.TextRange.LanguageID = 1033
    $s.TextFrame2.TextRange.ParagraphFormat.Alignment = $ppAlignCenter
    return $s
}

function Add-PanelHeading {
    param($Slide, $P, [string]$Title, [int]$Accent, [string]$Name)
    Add-Rect $Slide $P.X $P.Y 3 $P.H $Accent $Accent 0 0 $false ($Name + '_accent') | Out-Null
    Add-TextBox $Slide ($P.X + 6) $P.Y ($P.W - 6) 13 $Title 25 $C.Navy $ppAlignLeft $true $false ($Name + '_heading') $Title | Out-Null
}

function Get-Panel([int]$Row, [int]$Col) {
    $x0 = ($Col - 1) * $tileW
    $y0 = ($Row - 1) * $tileH
    $left = $(if ($Col -eq 1) { 20.0 } else { 13.0 })
    $right = $(if ($Col -eq 4) { 20.0 } else { 13.0 })
    $top = $(if ($Row -eq 1) { 20.0 } else { 13.0 })
    $bottom = $(if ($Row -eq 4) { 20.0 } else { 13.0 })
    return [pscustomobject]@{ X = $x0 + $left; Y = $y0 + $top; W = $tileW - $left - $right; H = $tileH - $top - $bottom }
}

function Add-BulletList {
    param($Slide, [double]$X, [double]$Y, [double]$W, [string[]]$Items, [double]$FontSize, [int]$Color, [int]$BulletColor, [double]$LineHeightMm = 9.0, [string]$Name = 'Bullets')
    for ($i = 0; $i -lt $Items.Count; $i++) {
        Add-Rect $Slide $X ($Y + $i * $LineHeightMm + 2.5) 2.3 2.3 $BulletColor $BulletColor 0 0 $false ($Name + '_bullet_' + $i) | Out-Null
        Add-TextBox $Slide ($X + 5) ($Y + $i * $LineHeightMm) ($W - 5) $LineHeightMm $Items[$i] $FontSize $Color $ppAlignLeft $false $false ($Name + '_text_' + $i) $Items[$i] | Out-Null
    }
}

function Add-KeyValueTable {
    param($Slide, [double]$X, [double]$Y, [double]$W, [double]$H, [object[]]$Rows, [string]$Name, [double]$FontSize = 13.0)
    $shape = $Slide.Shapes.AddTable($Rows.Count, 2, (MmToPt $X), (MmToPt $Y), (MmToPt $W), (MmToPt $H))
    $shape.Name = $Name
    $shape.Title = $Name
    $shape.AlternativeText = 'Editable table of SMACv2 configuration values.'
    $table = $shape.Table
    for ($r = 1; $r -le $Rows.Count; $r++) {
        for ($colIndex = 1; $colIndex -le 2; $colIndex++) {
            $cell = $table.Cell($r, $colIndex).Shape
            $cell.Fill.ForeColor.RGB = $(if (($r % 2) -eq 0) { $C.LighterGray } else { $C.White })
            $text = $(if ($colIndex -eq 1) { [string]$Rows[$r - 1].Key } else { [string]$Rows[$r - 1].Value })
            $cell.TextFrame2.TextRange.Text = $text
            $cell.TextFrame2.TextRange.Font.Name = 'Arial'
            $cell.TextFrame2.TextRange.Font.Size = [single]$FontSize
            $cell.TextFrame2.TextRange.Font.Bold = $(if ($colIndex -eq 1) { $msoTrue } else { $msoFalse })
            $cell.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $(if ($colIndex -eq 1) { $C.Navy } else { $C.Dark })
            $cell.TextFrame2.TextRange.LanguageID = 1033
            $cell.TextFrame2.MarginLeft = MmToPt 1.2
            $cell.TextFrame2.MarginRight = MmToPt 1.2
            $cell.TextFrame2.MarginTop = MmToPt 0.6
            $cell.TextFrame2.MarginBottom = MmToPt 0.6
            $cell.TextFrame2.VerticalAnchor = $msoAnchorMiddle
        }
    }
    $table.Columns.Item(1).Width = MmToPt ($W * 0.45)
    $table.Columns.Item(2).Width = MmToPt ($W * 0.55)
    return $shape
}

function Add-ResultTable {
    param($Slide, [double]$X, [double]$Y, [double]$W, [double]$H)
    $headers = @('Model', 'Env. steps', 'Wins', 'Win rate and Wilson 95% CI', 'Mean return and bootstrap 95% CI')
    $data = @(
        @('Q+FIX-sum', '8,796,203', '367/500', '73.4% [69.36%, 77.08%]', '16.820 [16.420, 17.215]'),
        @('MAPPO v3', '1,613,489', '203/500', '40.6% [36.38%, 44.96%]', '14.313 [13.713, 14.899]')
    )
    $shape = $Slide.Shapes.AddTable(3, 5, (MmToPt $X), (MmToPt $Y), (MmToPt $W), (MmToPt $H))
    $shape.Name = 'Frozen checkpoint evaluation table'
    $shape.Title = 'Frozen checkpoint evaluation table'
    $shape.AlternativeText = 'Comparison of frozen Q+FIX-sum and MAPPO v3 checkpoints over 500 greedy evaluation episodes.'
    $table = $shape.Table
    for ($colIndex = 1; $colIndex -le 5; $colIndex++) {
        $cell = $table.Cell(1, $colIndex).Shape
        $cell.Fill.ForeColor.RGB = $C.Navy
        $cell.TextFrame2.TextRange.Text = $headers[$colIndex - 1]
        $cell.TextFrame2.TextRange.Font.Name = 'Arial'
        $cell.TextFrame2.TextRange.Font.Size = 11
        $cell.TextFrame2.TextRange.Font.Bold = $msoTrue
        $cell.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $C.White
        $cell.TextFrame2.TextRange.LanguageID = 1033
        $cell.TextFrame2.TextRange.ParagraphFormat.Alignment = $ppAlignCenter
        $cell.TextFrame2.VerticalAnchor = $msoAnchorMiddle
    }
    for ($r = 2; $r -le 3; $r++) {
        for ($colIndex = 1; $colIndex -le 5; $colIndex++) {
            $cell = $table.Cell($r, $colIndex).Shape
            $cell.Fill.ForeColor.RGB = $(if ($r -eq 2) { $C.BlueLight } else { $C.OrangeLight })
            $cell.TextFrame2.TextRange.Text = $data[$r - 2][$colIndex - 1]
            $cell.TextFrame2.TextRange.Font.Name = 'Arial'
            $cell.TextFrame2.TextRange.Font.Size = 11.5
            $cell.TextFrame2.TextRange.Font.Bold = $(if ($colIndex -eq 1) { $msoTrue } else { $msoFalse })
            $cell.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $C.Dark
            $cell.TextFrame2.TextRange.LanguageID = 1033
            $cell.TextFrame2.TextRange.ParagraphFormat.Alignment = $(if ($colIndex -eq 1) { $ppAlignLeft } else { $ppAlignCenter })
            $cell.TextFrame2.VerticalAnchor = $msoAnchorMiddle
        }
    }
    $widths = @(0.15, 0.17, 0.12, 0.27, 0.29)
    for ($colIndex = 1; $colIndex -le 5; $colIndex++) { $table.Columns.Item($colIndex).Width = MmToPt ($W * $widths[$colIndex - 1]) }
    return $shape
}

function Add-Axes {
    param(
        $Slide,
        [double]$X,
        [double]$Y,
        [double]$W,
        [double]$H,
        [double]$XMax,
        [double]$YMax,
        [string]$YLabel,
        [string]$XLabel,
        [double[]]$XTicks,
        [double[]]$YTicks,
        [string]$Name,
        [double]$LabelFontSize = 9.5,
        [double]$TitleFontSize = 9.5
    )
    Add-LineMm $Slide $X ($Y + $H) ($X + $W) ($Y + $H) $C.Gray 1.2 $false $false ($Name + '_x_axis') | Out-Null
    Add-LineMm $Slide $X $Y $X ($Y + $H) $C.Gray 1.2 $false $false ($Name + '_y_axis') | Out-Null
    foreach ($tick in $XTicks) {
        $tx = $X + $W * ($tick / $XMax)
        Add-LineMm $Slide $tx ($Y + $H) $tx ($Y + $H + 1.8) $C.Gray 0.8 $false $false ($Name + '_xtick') | Out-Null
        Add-TextBox $Slide ($tx - 9) ($Y + $H + 2.0) 18 9 ([string]::Format('{0:0.#}', $tick / 1000000.0)) $LabelFontSize $C.Gray $ppAlignCenter $false $false ($Name + '_xlabel') '' $msoAnchorTop 0.1 | Out-Null
    }
    foreach ($tick in $YTicks) {
        $ty = $Y + $H * (1.0 - $tick / $YMax)
        Add-LineMm $Slide $X $ty ($X + $W) $ty $C.LightGray 0.6 $false $false ($Name + '_grid') | Out-Null
        Add-TextBox $Slide ($X - 17) ($ty - 4.5) 15 9 ([string]::Format('{0:0.#}', $tick)) $LabelFontSize $C.Gray $ppAlignRight $false $false ($Name + '_ylabel') '' $msoAnchorTop 0.1 | Out-Null
    }
    if (-not [string]::IsNullOrWhiteSpace($XLabel)) {
        Add-TextBox $Slide ($X + $W - 58) ($Y + $H + 10.5) 58 9 $XLabel $TitleFontSize $C.Gray $ppAlignRight $false $false ($Name + '_x_title') $XLabel $msoAnchorTop 0.1 | Out-Null
    }
    Add-TextBox $Slide ($X - 1) ($Y - 10) 72 9 $YLabel $TitleFontSize $C.Gray $ppAlignLeft $true $false ($Name + '_y_title') $YLabel $msoAnchorTop 0.1 | Out-Null
}

function Convert-ToPlotPoint {
    param([double]$X, [double]$Y, [double]$PlotX, [double]$PlotY, [double]$PlotW, [double]$PlotH, [double]$XMax, [double]$YMax)
    return [pscustomobject]@{ X = $PlotX + $PlotW * ($X / $XMax); Y = $PlotY + $PlotH * (1.0 - $Y / $YMax) }
}

function Add-Series {
    param($Slide, [object[]]$Points, [double]$PlotX, [double]$PlotY, [double]$PlotW, [double]$PlotH, [double]$XMax, [double]$YMax, [int]$Color, [double]$Weight, [double]$BreakThreshold, [string]$Name)
    for ($i = 1; $i -lt $Points.Count; $i++) {
        $p0 = $Points[$i - 1]
        $p1 = $Points[$i]
        if (($p1.X - $p0.X) -gt $BreakThreshold) { continue }
        $a = Convert-ToPlotPoint $p0.X $p0.Y $PlotX $PlotY $PlotW $PlotH $XMax $YMax
        $b = Convert-ToPlotPoint $p1.X $p1.Y $PlotX $PlotY $PlotW $PlotH $XMax $YMax
        Add-LineMm $Slide $a.X $a.Y $b.X $b.Y $Color $Weight $false $false ($Name + '_' + $i) | Out-Null
    }
}

function Add-IntervalWhisker {
    param($Slide, [double]$XValue, [double]$Mean, [double]$Low, [double]$High, [double]$PlotX, [double]$PlotY, [double]$PlotW, [double]$PlotH, [double]$XMax, [double]$YMax, [int]$Color, [string]$Name, [double]$MarkerMm = 4.5)
    $pm = Convert-ToPlotPoint $XValue $Mean $PlotX $PlotY $PlotW $PlotH $XMax $YMax
    $pl = Convert-ToPlotPoint $XValue $Low $PlotX $PlotY $PlotW $PlotH $XMax $YMax
    $ph = Convert-ToPlotPoint $XValue $High $PlotX $PlotY $PlotW $PlotH $XMax $YMax
    Add-LineMm $Slide $pm.X $ph.Y $pm.X $pl.Y $Color 1.2 $false $false ($Name + '_whisker') | Out-Null
    Add-LineMm $Slide ($pm.X - 2) $ph.Y ($pm.X + 2) $ph.Y $Color 1.2 $false $false ($Name + '_cap_high') | Out-Null
    Add-LineMm $Slide ($pm.X - 2) $pl.Y ($pm.X + 2) $pl.Y $Color 1.2 $false $false ($Name + '_cap_low') | Out-Null
    $marker = $Slide.Shapes.AddShape($msoShapeOval, (MmToPt ($pm.X - $MarkerMm / 2)), (MmToPt ($pm.Y - $MarkerMm / 2)), (MmToPt $MarkerMm), (MmToPt $MarkerMm))
    $marker.Name = $Name + '_marker'
    $marker.Fill.ForeColor.RGB = $Color
    $marker.Line.ForeColor.RGB = $C.White
    $marker.Line.Weight = 0.8
}

function Read-Metrics([string]$Path, [string]$Field) {
    $items = [System.Collections.Generic.List[object]]::new()
    foreach ($line in Get-Content -Encoding UTF8 $Path) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $row = $line | ConvertFrom-Json
        $value = [double]$row.$Field
        $items.Add([pscustomobject]@{ X = [double]$row.environment_steps; Y = $value })
    }
    return $items.ToArray()
}

function Add-PictureContained {
    param($Slide, [string]$Path, [double]$X, [double]$Y, [double]$W, [double]$H, [string]$Name, [string]$AltText)
    $pic = $Slide.Shapes.AddPicture($Path, $msoFalse, $msoTrue, (MmToPt $X), (MmToPt $Y), -1, -1)
    $naturalWidth = [double]$pic.Width
    $naturalHeight = [double]$pic.Height
    $scale = [Math]::Min((MmToPt $W) / $naturalWidth, (MmToPt $H) / $naturalHeight)
    # Assign both final dimensions while the aspect lock is disabled.  Setting
    # Width and then Height with the lock enabled applies the scale twice in
    # PowerPoint COM and produces an unexpectedly tiny image.
    $pic.LockAspectRatio = $msoFalse
    $pic.Width = [single]($naturalWidth * $scale)
    $pic.Height = [single]($naturalHeight * $scale)
    $pic.LockAspectRatio = $msoTrue
    $pic.Left = MmToPt ($X + ($W - $pic.Width * 25.4 / 72.0) / 2.0)
    $pic.Top = MmToPt ($Y + ($H - $pic.Height * 25.4 / 72.0) / 2.0)
    $pic.Name = $Name
    $pic.Title = $Name
    $pic.AlternativeText = $AltText
    return $pic
}

if ($HelpersOnly) {
    return
}

$paperWin = @(Import-Csv -Encoding UTF8 $winCurveCsvPath | ForEach-Object { [pscustomobject]@{ X = [double]$_.environment_steps; Y = [double]$_.paper_mean; Low = [double]$_.paper_ci_low; High = [double]$_.paper_ci_high } })
$paperRet = @(Import-Csv -Encoding UTF8 $returnCurveCsvPath | ForEach-Object { [pscustomobject]@{ X = [double]$_.environment_steps; Y = [double]$_.paper_mean; Low = [double]$_.paper_ci_low; High = [double]$_.paper_ci_high } })
if ($paperWin.Count -lt 20 -or $paperRet.Count -lt 20) { throw 'Q+FIX paper curve CSV is incomplete.' }

$ppt = $null
$deck = $null
$slide = $null
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $ppt.DisplayAlerts = 1
    $deck = $ppt.Presentations.Add($msoFalse)
    $deck.PageSetup.SlideWidth = $slideWidthPt
    $deck.PageSetup.SlideHeight = $slideHeightPt
    $slide = $deck.Slides.Add(1, $ppLayoutBlank)
    $slide.FollowMasterBackground = $msoFalse
    $slide.Background.Fill.ForeColor.RGB = $C.White

    # Title row: four independent A4-safe modules.
    $p = Get-Panel 1 1
    Add-Rect $slide $p.X $p.Y $p.W $p.H $C.BlueLight $C.BlueLight 0 0 $true 'Title_QFIX_background' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 17) ($p.W - 16) 30 'IGM VALUE' 38 $C.Blue $ppAlignLeft $true $false 'Title_IGM' 'Title module: IGM value factorization.' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 49) ($p.W - 16) 42 'FACTORIZATION' 43 $C.Navy $ppAlignLeft $true $false 'Title_Factorization' '' | Out-Null
    Add-LineMm $slide ($p.X + 8) ($p.Y + 98) ($p.X + $p.W - 8) ($p.Y + 98) $C.Blue 2.3 | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 105) ($p.W - 16) 38 'Q+FIX-sum preserves decentralized greedy execution through an IGM-consistent joint value.' 21 $C.Dark $ppAlignLeft $false $false 'Title_QFIX_summary' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 148) ($p.W - 16) 17 'STRUCTURED JOINT-VALUE LEARNING' 16 $C.Blue $ppAlignLeft $true $false 'Title_QFIX_kicker' '' | Out-Null

    $p = Get-Panel 1 2
    Add-Rect $slide $p.X $p.Y $p.W $p.H $C.OrangeLight $C.OrangeLight 0 0 $true 'Title_MAPPO_background' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 8) ($p.W - 16) 27 'VS.' 28 $C.Orange $ppAlignLeft $true $false 'Title_VS' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 40) ($p.W - 16) 37 'POLICY' 43 $C.Navy $ppAlignLeft $true $false 'Title_Policy' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 78) ($p.W - 16) 42 'OPTIMIZATION' 43 $C.Navy $ppAlignLeft $true $false 'Title_Optimization' '' | Out-Null
    Add-LineMm $slide ($p.X + 8) ($p.Y + 126) ($p.X + $p.W - 8) ($p.Y + 126) $C.Orange 2.3 | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 133) ($p.W - 16) 29 'Recurrent MAPPO learns decentralized policies with PPO and a centralized critic.' 19 $C.Dark $ppAlignLeft $false $false 'Title_MAPPO_summary' '' | Out-Null

    $p = Get-Panel 1 3
    Add-Rect $slide $p.X $p.Y $p.W $p.H $C.LighterGray $C.LighterGray 0 0 $true 'Title_SMAC_background' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 10) ($p.W - 16) 27 'IN' 29 $C.Gray $ppAlignLeft $true $false 'Title_IN' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 39) ($p.W - 16) 47 'SMACv2' 47 $C.Navy $ppAlignLeft $true $false 'Title_SMACv2' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 93) ($p.W - 16) 18 'RESEARCH QUESTION' 14 $C.Blue $ppAlignLeft $true $false 'Research_question_kicker' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 111) ($p.W - 16) 50 'Under a matched environment-step budget, how do the methods differ in sample efficiency, training stability, and greedy win rate?' 19 $C.Dark $ppAlignLeft $false $false 'Research_question' 'Research question for the poster.' | Out-Null

    $p = Get-Panel 1 4
    Add-Rect $slide $p.X $p.Y $p.W $p.H $C.Navy $C.Navy 0 0 $true 'Title_identity_background' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 9) ($p.W - 16) 50 'Reproducing Q+FIX-sum and Recurrent MAPPO' 30 $C.White $ppAlignLeft $true $false 'Poster_subtitle' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 63) ($p.W - 16) 18 'Eric Chen | chen.zeyu@northeastern.edu' 17 $C.White $ppAlignLeft $true $false 'Author' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 84) ($p.W - 16) 28 'CS 5180 - Reinforcement Learning and Sequential Decision Making`nFall 2026 | Instructor: Robert Platt' 14.5 $C.White $ppAlignLeft $false $false 'Course' '' | Out-Null
    Add-Rect $slide ($p.X + 8) ($p.Y + 121) ($p.W - 16) 45 (Rgb 255 255 255) (Rgb 255 255 255) 0 0.87 $true 'Current_evidence_box' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 127) ($p.W - 28) 35 'CURRENT EVIDENCE`n500-episode greedy evaluations are complete. Checkpoints use unequal budgets; the matched-budget comparison remains open.' 14.5 $C.White $ppAlignLeft $false $false 'Current_evidence' '' | Out-Null

    # R2C1: benchmark and screenshot.
    $p = Get-Panel 2 1
    Add-PanelHeading $slide $p 'SMACv2 benchmark' $C.Navy 'R2C1'
    Add-TextBox $slide ($p.X + 6) ($p.Y + 15) ($p.W - 6) 14 'Cooperative control under partial observability' 17.5 $C.Dark $ppAlignLeft $true $false 'Benchmark_subtitle' '' | Out-Null
    Add-PictureContained $slide $screenshotPath ($p.X + 6) ($p.Y + 31) 164 103 'SMACv2 implementation screenshot' 'Live SMACv2 Terran 5v5 episode produced by the local implementation. The debug overlay records unit creation and matching.' | Out-Null
    $benchRows = @(
        [pscustomobject]@{ Key = 'Scenario'; Value = 'Terran 5v5' },
        [pscustomobject]@{ Key = 'Map / diff.'; Value = '10gen_terran / 7' },
        [pscustomobject]@{ Key = 'Agents / actions'; Value = '5 / 11 discrete' },
        [pscustomobject]@{ Key = 'Obs. / state'; Value = '82 / 120' },
        [pscustomobject]@{ Key = 'Reward / limit'; Value = 'Dense / 200 steps' },
        [pscustomobject]@{ Key = 'Train seed'; Value = '1' }
    )
    Add-KeyValueTable $slide ($p.X + 176) ($p.Y + 31) ($p.W - 176) 103 $benchRows 'SMACv2 configuration table' 11.5 | Out-Null
    Add-TextBox $slide ($p.X + 6) ($p.Y + 138) ($p.W - 6) 39 'Agents act from local information; centralized state is available only during training. The screenshot is a live integration/debugging capture, not decorative artwork.' 15.5 $C.Dark $ppAlignLeft $false $false 'Benchmark_caption' '' | Out-Null

    # R2C2: algorithm comparison.
    $p = Get-Panel 2 2
    Add-PanelHeading $slide $p 'Two CTDE routes to coordination' $C.Purple 'R2C2'
    Add-Rect $slide ($p.X + 6) ($p.Y + 18) ($p.W - 12) 61 $C.BlueLight $C.Blue 1.0 0 $true 'QFIX_comparison_block' | Out-Null
    Add-TextBox $slide ($p.X + 13) ($p.Y + 24) 165 13 'Q+FIX-sum' 21 $C.Blue $ppAlignLeft $true $false 'QFIX_comparison_title' '' | Out-Null
    Add-TextBox $slide ($p.X + 13) ($p.Y + 39) 172 35 'IGM-based value factorization. A centralized mixer learns a joint action value while preserving decentralized greedy actions from per-agent utilities.' 15.5 $C.Dark $ppAlignLeft $false $false 'QFIX_comparison_body' '' | Out-Null
    for ($i = 0; $i -lt 3; $i++) { Add-CircleLabel $slide ($p.X + 203 + 18 * $i) ($p.Y + 39) 12 $C.Blue ('Q' + ($i + 1)) 8 ('QFIX_agent_' + $i) | Out-Null }
    Add-LineMm $slide ($p.X + 203) ($p.Y + 51) ($p.X + 247) ($p.Y + 64) $C.Blue 1.2 $false $true 'QFIX_mixer_arrow' | Out-Null
    Add-Rect $slide ($p.X + 221) ($p.Y + 58) 39 14 $C.Blue $C.Blue 0 0 $true 'QFIX_mixer_box' | Out-Null
    Add-TextBox $slide ($p.X + 221) ($p.Y + 59) 39 11 'MIXER' 10 $C.White $ppAlignCenter $true $false 'QFIX_mixer_label' '' $msoAnchorMiddle | Out-Null

    Add-Rect $slide ($p.X + 6) ($p.Y + 85) ($p.W - 12) 61 $C.OrangeLight $C.Orange 1.0 0 $true 'MAPPO_comparison_block' | Out-Null
    Add-TextBox $slide ($p.X + 13) ($p.Y + 91) 165 13 'Recurrent MAPPO' 21 $C.Orange $ppAlignLeft $true $false 'MAPPO_comparison_title' '' | Out-Null
    Add-TextBox $slide ($p.X + 13) ($p.Y + 106) 172 35 'Policy optimization without an IGM constraint. A shared recurrent actor executes locally; an agent-specific centralized critic supplies value targets.' 15.5 $C.Dark $ppAlignLeft $false $false 'MAPPO_comparison_body' '' | Out-Null
    Add-Rect $slide ($p.X + 207) ($p.Y + 96) 49 15 $C.Orange $C.Orange 0 0 $true 'MAPPO_actor_box' | Out-Null
    Add-TextBox $slide ($p.X + 207) ($p.Y + 97) 49 12 'GRU ACTOR' 9.5 $C.White $ppAlignCenter $true $false 'MAPPO_actor_label' '' $msoAnchorMiddle | Out-Null
    Add-Rect $slide ($p.X + 207) ($p.Y + 119) 49 15 $C.Navy $C.Navy 0 0 $true 'MAPPO_critic_box' | Out-Null
    Add-TextBox $slide ($p.X + 207) ($p.Y + 120) 49 12 'CENTRAL CRITIC' 8.5 $C.White $ppAlignCenter $true $false 'MAPPO_critic_label' '' $msoAnchorMiddle | Out-Null
    Add-LineMm $slide ($p.X + 231) ($p.Y + 119) ($p.X + 231) ($p.Y + 112) $C.Navy 1.2 $false $true 'MAPPO_critic_actor_arrow' | Out-Null
    Add-Rect $slide ($p.X + 6) ($p.Y + 153) ($p.W - 12) 25 $C.LighterGray $C.LightGray 0.8 0 $true 'Comparison_takeaway_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 157) ($p.W - 24) 17 'Q+FIX-sum constrains joint-value structure; MAPPO learns coordination through clipped policy optimization and centralized value learning.' 14.5 $C.Navy $ppAlignLeft $true $false 'Comparison_takeaway' '' | Out-Null

    # R2C3: win-rate chart.
    $p = Get-Panel 2 3
    Add-PanelHeading $slide $p 'Greedy win rate vs. environment steps' $C.Blue 'R2C3'
    $plotX = $p.X + 22; $plotY = $p.Y + 31; $plotW = $p.W - 34; $plotH = 101
    Add-Axes $slide $plotX $plotY $plotW $plotH 10050000 1.0 'Win rate' '' @(0, 2000000, 4000000, 6000000, 8000000, 10000000) @(0, 0.25, 0.5, 0.75, 1.0) 'WinPlot'
    Add-Series $slide $paperWin $plotX $plotY $plotW $plotH 10050000 1.0 $C.Blue 1.8 200000 'PaperWin'
    for ($i = 0; $i -lt $paperWin.Count; $i += 10) {
        $r = $paperWin[$i]
        $a = Convert-ToPlotPoint $r.X $r.Low $plotX $plotY $plotW $plotH 10050000 1.0
        $b = Convert-ToPlotPoint $r.X $r.High $plotX $plotY $plotW $plotH 10050000 1.0
        Add-LineMm $slide $a.X $a.Y $b.X $b.Y $C.Blue 3.5 $false $false ('PaperWinBand_' + $i) | ForEach-Object { $_.Line.Transparency = 0.72 }
    }
    Add-IntervalWhisker $slide 8796203 0.734 0.6936 0.7708 $plotX $plotY $plotW $plotH 10050000 1.0 $C.Blue 'LocalQFIXWin' 5.5
    Add-IntervalWhisker $slide 1613489 0.406 0.3638 0.4496 $plotX $plotY $plotW $plotH 10050000 1.0 $C.Orange 'LocalMAPPOWin' 5.5
    Add-TextBox $slide ($p.X + 8) ($p.Y + 141) 125 12 'Q+FIX-sum  73.4% | 367/500 | 8.796M' 11.5 $C.Blue $ppAlignLeft $true $false 'QFIX_win_callout' '' | Out-Null
    Add-TextBox $slide ($p.X + 137) ($p.Y + 141) 126 12 'MAPPO v3  40.6% | 203/500 | 1.613M' 11.5 $C.Orange $ppAlignLeft $true $false 'MAPPO_win_callout' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 154) ($p.W - 16) 10 'Observed gap: +32.8 percentage points; independent 95% CI [26.86, 38.40].' 11.5 $C.Navy $ppAlignLeft $true $false 'Win_gap' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 165) ($p.W - 16) 17 'Paper line / light whiskers: five training runs. Local CIs: evaluation episodes for one checkpoint. Unequal budgets prevent a matched-budget ranking.' 10 $C.Gray $ppAlignLeft $false $true 'Win_method_note' '' | Out-Null

    # R2C4: return chart.
    $p = Get-Panel 2 4
    Add-PanelHeading $slide $p 'Mean episode return vs. environment steps' $C.Orange 'R2C4'
    $plotX = $p.X + 22; $plotY = $p.Y + 31; $plotW = $p.W - 34; $plotH = 101
    Add-Axes $slide $plotX $plotY $plotW $plotH 10050000 22.0 'Mean return' '' @(0, 2000000, 4000000, 6000000, 8000000, 10000000) @(0, 5, 10, 15, 20) 'ReturnPlot'
    Add-Series $slide $paperRet $plotX $plotY $plotW $plotH 10050000 22.0 $C.Blue 1.8 200000 'PaperReturn'
    for ($i = 0; $i -lt $paperRet.Count; $i += 10) {
        $r = $paperRet[$i]
        $a = Convert-ToPlotPoint $r.X $r.Low $plotX $plotY $plotW $plotH 10050000 22.0
        $b = Convert-ToPlotPoint $r.X $r.High $plotX $plotY $plotW $plotH 10050000 22.0
        Add-LineMm $slide $a.X $a.Y $b.X $b.Y $C.Blue 3.5 $false $false ('PaperReturnBand_' + $i) | ForEach-Object { $_.Line.Transparency = 0.72 }
    }
    Add-IntervalWhisker $slide 8796203 16.820 16.420 17.215 $plotX $plotY $plotW $plotH 10050000 22.0 $C.Blue 'LocalQFIXReturn' 5.5
    Add-IntervalWhisker $slide 1613489 14.313 13.713 14.899 $plotX $plotY $plotW $plotH 10050000 22.0 $C.Orange 'LocalMAPPOReturn' 5.5
    Add-TextBox $slide ($p.X + 8) ($p.Y + 141) ($p.W - 16) 10 'Q+FIX-sum  16.820 | 95% CI [16.420, 17.215]' 11 $C.Blue $ppAlignLeft $true $false 'QFIX_return_callout' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 152) ($p.W - 16) 10 'MAPPO v3  14.313 | 95% CI [13.713, 14.899]' 11 $C.Orange $ppAlignLeft $true $false 'MAPPO_return_callout' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 163) ($p.W - 16) 19 'Return is dense shaped reward, not win probability. The incomplete local Q+FIX history is not reconstructed.' 10 $C.Gray $ppAlignLeft $false $true 'Return_method_note' '' | Out-Null

    # R3C1: Q+FIX principle.
    $p = Get-Panel 3 1
    Add-PanelHeading $slide $p 'Q+FIX-sum: IGM-consistent value learning' $C.Blue 'R3C1'
    Add-Rect $slide ($p.X + 7) ($p.Y + 20) ($p.W - 14) 33 $C.BlueLight $C.Blue 0.8 0 $true 'QFIX_equation1_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 25) ($p.W - 24) 22 'arg max_a Q_tot(h,a) = (arg max_ai Q_i(h_i,a_i)) for i = 1,...,n' 20 $C.Navy $ppAlignCenter $true $false 'QFIX_IGM_equation' 'IGM condition: the joint greedy action equals the tuple of per-agent greedy actions.' $msoAnchorMiddle | Out-Null
    Add-Rect $slide ($p.X + 7) ($p.Y + 58) ($p.W - 14) 38 $C.LighterGray $C.LightGray 0.8 0 $true 'QFIX_equation2_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 63) ($p.W - 24) 27 'Q_tot = sum_i Q_i + w(s,a) * stopgrad(sum_i A_i) + b(s)`nA_i = Q_i - max_ai Q_i' 18 $C.Dark $ppAlignCenter $true $false 'QFIX_sum_equation' 'Q+FIX-sum joint value equation.' $msoAnchorMiddle | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 102) ($p.W - 16) 41 'Because A_i <= 0 and w(s,a) > -1, the effective advantage coefficient 1+w remains positive. Individual greedy actions stay joint-greedy. Training is centralized; execution is decentralized.' 15.5 $C.Dark $ppAlignLeft $false $false 'QFIX_explanation' '' | Out-Null
    Add-Rect $slide ($p.X + 7) ($p.Y + 148) ($p.W - 14) 30 $C.BlueLight $C.Blue 0.8 0 $true 'QFIX_qualifier_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 152) ($p.W - 24) 22 'Qualifier: the state-only SMACv2 construction satisfies stateful IGM; the paper does not establish IGM-completeness for this state-only variant.' 12.5 $C.Navy $ppAlignLeft $false $true 'QFIX_qualifier' '' | Out-Null

    # R3C2: revisions.
    $p = Get-Panel 3 2
    Add-PanelHeading $slide $p 'Three MAPPO revisions exposed failure modes' $C.Purple 'R3C2'
    $revs = @(
        [pscustomobject]@{ Y = 20; H = 46; Color = $C.Gray; Fill = $C.LighterGray; Title = 'v1 - critic instability'; Body = 'Critic loss peaked at 33.694, then policy performance collapsed. No literal NaN or Inf. Endpoint: 1.241M steps | 0% rolling wins | 0.623 return.' },
        [pscustomobject]@{ Y = 70; H = 49; Color = $C.Purple; Fill = $C.PurpleLight; Title = 'v2 - stable scale, retained death-value masking'; Body = 'Reached 54% rolling wins at 1.646M steps, then collapsed. Endpoint: 2.170M steps | 1% | 4.651. This observation does not isolate the mask as the cause.' },
        [pscustomobject]@{ Y = 123; H = 50; Color = $C.Orange; Fill = $C.OrangeLight; Title = 'v3 - corrected training semantics'; Body = 'Split policy/value masks; post-death value learning; debiased EMA ValueNorm; >=3,200 complete-episode transitions/update; recovery, resume, latest, and training-metric-best checkpoints.' }
    )
    for ($i = 0; $i -lt $revs.Count; $i++) {
        $r = $revs[$i]
        Add-Rect $slide ($p.X + 7) ($p.Y + $r.Y) ($p.W - 14) $r.H $r.Fill $r.Color 0.9 0 $true ('Revision_' + $i) | Out-Null
        Add-TextBox $slide ($p.X + 13) ($p.Y + $r.Y + 4) ($p.W - 26) 11 $r.Title 16 $r.Color $ppAlignLeft $true $false ('Revision_title_' + $i) '' | Out-Null
        Add-TextBox $slide ($p.X + 13) ($p.Y + $r.Y + 17) ($p.W - 26) ($r.H - 20) $r.Body 13 $C.Dark $ppAlignLeft $false $false ('Revision_body_' + $i) '' | Out-Null
    }
    Add-TextBox $slide ($p.X + 8) ($p.Y + 175) ($p.W - 16) 9 'Reconstructed from code, configurations, checkpoints, and logs. The real early gap in v2 remains blank.' 10 $C.Gray $ppAlignLeft $false $true 'Revision_footer' '' | Out-Null

    # R3C3: MAPPO stability curves.
    $p = Get-Panel 3 3
    Add-PanelHeading $slide $p 'Implementation choices changed MAPPO stability' $C.Orange 'R3C3'
    $v1Win = Read-Metrics $v1Metrics 'recent_win_rate'; $v2Win = Read-Metrics $v2Metrics 'recent_win_rate'; $v3Win = Read-Metrics $v3Metrics 'recent_win_rate'
    $v1Ret = Read-Metrics $v1Metrics 'recent_mean_return'; $v2Ret = Read-Metrics $v2Metrics 'recent_mean_return'; $v3Ret = Read-Metrics $v3Metrics 'recent_mean_return'
    $plotX = $p.X + 25; $plotW = $p.W - 37; $plotY1 = $p.Y + 30; $plotH = 52; $plotY2 = $p.Y + 105
    Add-Axes $slide $plotX $plotY1 $plotW $plotH 2200000 0.6 'Rolling win rate' '' @(0, 1000000, 2000000) @(0, 0.3, 0.6) 'StabilityWin'
    Add-Series $slide $v1Win $plotX $plotY1 $plotW $plotH 2200000 0.6 $C.Gray 1.2 20000 'V1Win'
    Add-Series $slide $v2Win $plotX $plotY1 $plotW $plotH 2200000 0.6 $C.Purple 1.2 20000 'V2Win'
    Add-Series $slide $v3Win $plotX $plotY1 $plotW $plotH 2200000 0.6 $C.Orange 2.0 40000 'V3Win'
    Add-Axes $slide $plotX $plotY2 $plotW $plotH 2200000 22.0 'Rolling return' 'Environment steps (M)' @(0, 1000000, 2000000) @(0, 10, 20) 'StabilityReturn'
    Add-Series $slide $v1Ret $plotX $plotY2 $plotW $plotH 2200000 22.0 $C.Gray 1.2 20000 'V1Return'
    Add-Series $slide $v2Ret $plotX $plotY2 $plotW $plotH 2200000 22.0 $C.Purple 1.2 20000 'V2Return'
    Add-Series $slide $v3Ret $plotX $plotY2 $plotW $plotH 2200000 22.0 $C.Orange 2.0 40000 'V3Return'
    Add-TextBox $slide ($p.X + 8) ($p.Y + 88) 79 10 'v1: value-loss explosion' 10.5 $C.Gray $ppAlignLeft $true $false 'Stability_label_v1' '' | Out-Null
    Add-TextBox $slide ($p.X + 91) ($p.Y + 88) 91 10 'v2: intermediate peak, collapse' 10.5 $C.Purple $ppAlignLeft $true $false 'Stability_label_v2' '' | Out-Null
    Add-TextBox $slide ($p.X + 186) ($p.Y + 88) 77 10 'v3: masks + EMA' 10.5 $C.Orange $ppAlignLeft $true $false 'Stability_label_v3' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 171) ($p.W - 16) 11 'Rolling 100-episode training statistics are diagnostics, not greedy evaluation. The true v2 log gap remains blank.' 9.5 $C.Gray $ppAlignLeft $false $true 'Stability_footer' '' | Out-Null

    # R3C4: final evaluation table.
    $p = Get-Panel 3 4
    Add-PanelHeading $slide $p 'Frozen-checkpoint greedy evaluation' $C.Navy 'R3C4'
    Add-ResultTable $slide ($p.X + 6) ($p.Y + 22) ($p.W - 12) 91 | Out-Null
    Add-Rect $slide ($p.X + 6) ($p.Y + 119) ($p.W - 12) 30 $C.LighterGray $C.LightGray 0.8 0 $true 'Budget_caveat_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 123) ($p.W - 24) 22 'Q+FIX-sum used 5.45x as many environment steps. The +32.8-point win-rate gap is descriptive, not a fair sample-efficiency estimate.' 14 $C.Navy $ppAlignLeft $true $false 'Budget_caveat' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 154) ($p.W - 16) 28 'Each interval quantifies 500 evaluation episodes conditional on one trained checkpoint. It does not measure variation across independent training runs.' 12 $C.Gray $ppAlignLeft $false $true 'Evaluation_method_note' '' | Out-Null

    # R4C1: recurrent MAPPO principle.
    $p = Get-Panel 4 1
    Add-PanelHeading $slide $p 'Recurrent MAPPO: centralized value, local policies' $C.Orange 'R4C1'
    Add-Rect $slide ($p.X + 7) ($p.Y + 20) ($p.W - 14) 32 $C.OrangeLight $C.Orange 0.8 0 $true 'MAPPO_equation_box' | Out-Null
    Add-TextBox $slide ($p.X + 12) ($p.Y + 25) ($p.W - 24) 22 'L_clip = E[min(r_t A_t, clip(r_t, 1-eps, 1+eps) A_t)]' 19 $C.Navy $ppAlignCenter $true $false 'MAPPO_equation' 'Clipped PPO policy objective.' $msoAnchorMiddle | Out-Null
    for ($i = 0; $i -lt 3; $i++) { Add-CircleLabel $slide ($p.X + 25 + 24 * $i) ($p.Y + 79) 14 $C.Orange ('A' + ($i + 1)) 8 ('MAPPO_agent_' + $i) | Out-Null }
    Add-Rect $slide ($p.X + 94) ($p.Y + 68) 62 22 $C.Orange $C.Orange 0 0 $true 'Shared_GRU_box' | Out-Null
    Add-TextBox $slide ($p.X + 94) ($p.Y + 71) 62 15 'SHARED GRU ACTOR' 11 $C.White $ppAlignCenter $true $false 'Shared_GRU_label' '' $msoAnchorMiddle | Out-Null
    Add-LineMm $slide ($p.X + 76) ($p.Y + 79) ($p.X + 94) ($p.Y + 79) $C.Orange 1.5 $false $true 'Agent_actor_arrow' | Out-Null
    Add-Rect $slide ($p.X + 181) ($p.Y + 62) 73 34 $C.Navy $C.Navy 0 0 $true 'Central_critic_box' | Out-Null
    Add-TextBox $slide ($p.X + 181) ($p.Y + 67) 73 24 'AGENT-SPECIFIC`nCENTRAL CRITIC' 11 $C.White $ppAlignCenter $true $false 'Central_critic_label' '' $msoAnchorMiddle | Out-Null
    Add-LineMm $slide ($p.X + 181) ($p.Y + 79) ($p.X + 157) ($p.Y + 79) $C.Navy 1.5 $false $true 'Critic_actor_arrow' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 101) ($p.W - 16) 28 'Actor input: local observation + previous action + agent ID + recurrent state. Critic input: state + local observation + available actions + agent ID. GAE supplies advantages.' 14 $C.Dark $ppAlignLeft $false $false 'MAPPO_architecture_text' '' | Out-Null
    $maskItems = @(
        'Policy mask: exclude inactive agents from actor loss.',
        'Value mask: retain valid timesteps, including post-death targets.',
        'Death input: zero state, observation, and actions; keep agent ID.'
    )
    Add-BulletList $slide ($p.X + 8) ($p.Y + 133) ($p.W - 16) $maskItems 12.5 $C.Dark $C.Orange 12 'MAPPO_masks'

    # R4C2: setup and engineering.
    $p = Get-Panel 4 2
    Add-PanelHeading $slide $p 'Experimental protocol and engineering work' $C.Purple 'R4C2'
    Add-TextBox $slide ($p.X + 8) ($p.Y + 20) 119 12 'EVALUATION PROTOCOL' 13 $C.Purple $ppAlignLeft $true $false 'Protocol_heading' '' | Out-Null
    $protocolItems = @('One training seed per model', '500 greedy episodes per checkpoint', 'Primary: greedy win rate', 'Secondary: mean episode return', 'Efficiency: environment steps', 'Stability: rolling latest 100 episodes')
    Add-BulletList $slide ($p.X + 8) ($p.Y + 34) 122 $protocolItems 12.5 $C.Dark $C.Purple 12 'Protocol_list'
    Add-TextBox $slide ($p.X + 143) ($p.Y + 20) 119 12 'IMPLEMENTED AND DEBUGGED' 13 $C.Orange $ppAlignLeft $true $false 'Engineering_heading' '' | Out-Null
    $engItems = @('Q+FIX-sum and recurrent MAPPO', 'Death-aware policy/value masks', 'Post-death critic training', 'EMA ValueNorm with output preservation', 'SC2 protocol recovery', 'Resume, latest, and best persistence', 'Reproducible greedy evaluation')
    Add-BulletList $slide ($p.X + 143) ($p.Y + 34) 121 $engItems 12.5 $C.Dark $C.Orange 12 'Engineering_list'
    Add-Rect $slide ($p.X + 8) ($p.Y + 127) ($p.W - 16) 42 $C.LighterGray $C.LightGray 0.8 0 $true 'Hardware_box' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 132) ($p.W - 28) 32 'Windows 11 | Python 3.11.9 | PyTorch 2.14.1 + CUDA 13.2`ni9-14900HX | RTX 4060 Laptop 8 GB | 32 GB RAM' 13.5 $C.Navy $ppAlignCenter $true $false 'Hardware_text' '' $msoAnchorMiddle | Out-Null

    # R4C3: return vs. win-rate mismatch.
    $p = Get-Panel 4 3
    Add-PanelHeading $slide $p 'Why return and win rate can disagree' $C.Gold 'R4C3'
    Add-TextBox $slide ($p.X + 8) ($p.Y + 20) ($p.W - 16) 15 'Higher shaped return does not guarantee a higher probability of victory' 16.5 $C.Navy $ppAlignLeft $true $false 'Mismatch_subtitle' '' | Out-Null
    Add-Rect $slide ($p.X + 8) ($p.Y + 44) 102 50 (Rgb 255 247 220) $C.Gold 1.0 0 $true 'Dense_reward_box' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 49) 90 13 'DENSE RETURN' 15 $C.Gold $ppAlignCenter $true $false 'Dense_reward_title' '' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 64) 90 25 'Damage`nShield damage`nEnemy eliminations' 13.5 $C.Dark $ppAlignCenter $false $false 'Dense_reward_body' '' | Out-Null
    Add-Rect $slide ($p.X + 161) ($p.Y + 44) 102 50 $C.BlueLight $C.Blue 1.0 0 $true 'Win_rate_box' | Out-Null
    Add-TextBox $slide ($p.X + 167) ($p.Y + 49) 90 13 'BINARY WIN RATE' 15 $C.Blue $ppAlignCenter $true $false 'Win_rate_title' '' | Out-Null
    Add-TextBox $slide ($p.X + 167) ($p.Y + 64) 90 25 'Positioning`nFocus fire`nComplete victory' 13.5 $C.Dark $ppAlignCenter $false $false 'Win_rate_body' '' | Out-Null
    Add-LineMm $slide ($p.X + 112) ($p.Y + 69) ($p.X + 157) ($p.Y + 69) $C.Gray 2 $true $true 'Mismatch_arrow' | Out-Null
    Add-TextBox $slide ($p.X + 114) ($p.Y + 54) 41 12 'related, not equal' 10.5 $C.Gray $ppAlignCenter $true $false 'Mismatch_arrow_label' '' | Out-Null
    Add-Rect $slide ($p.X + 8) ($p.Y + 105) ($p.W - 16) 40 $C.OrangeLight $C.Orange 0.8 0 $true 'Mismatch_example_box' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 110) ($p.W - 28) 30 'MAPPO v3, update 250 -> 260:`nrolling return 8.848 -> 11.522, while rolling win rate 27% -> 16%' 16 $C.Orange $ppAlignCenter $true $false 'Mismatch_example' '' $msoAnchorMiddle | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 151) ($p.W - 16) 24 'A policy can damage or eliminate enemies yet fail to finish the battle. The rolling windows overlap; this illustrates metric mismatch, not causality.' 12 $C.Gray $ppAlignLeft $false $true 'Mismatch_note' '' | Out-Null

    # R4C4: limitations, future, conclusion, references.
    $p = Get-Panel 4 4
    Add-PanelHeading $slide $p 'Limitations, next steps, and conclusion' $C.Navy 'R4C4'
    Add-TextBox $slide ($p.X + 8) ($p.Y + 19) 78 10 'LIMITATIONS' 12.5 $C.Purple $ppAlignLeft $true $false 'Limitations_heading' '' | Out-Null
    Add-BulletList $slide ($p.X + 8) ($p.Y + 31) 124 @('One training seed', 'Unequal checkpoint budgets', 'Incomplete local Q+FIX history', 'A real early gap in the v2 log') 11.5 $C.Dark $C.Purple 10 'Limitations_list'
    Add-TextBox $slide ($p.X + 143) ($p.Y + 19) 78 10 'NEXT STEPS' 12.5 $C.Orange $ppAlignLeft $true $false 'Next_steps_heading' '' | Out-Null
    Add-BulletList $slide ($p.X + 143) ($p.Y + 31) 113 @('Shared environment-step budget', 'Three to five independent seeds', 'Matched 500-episode evaluations', 'More SMACv2 scenarios') 11.5 $C.Dark $C.Orange 10 'Next_steps_list'
    Add-Rect $slide ($p.X + 8) ($p.Y + 75) ($p.W - 16) 48 $C.Navy $C.Navy 0 0 $true 'Conclusion_box' | Out-Null
    Add-TextBox $slide ($p.X + 14) ($p.Y + 80) ($p.W - 28) 38 'PRELIMINARY CONCLUSION`nBoth checkpoints learned coordination. Q+FIX-sum reached 73.4% at 8.80M steps; MAPPO reached 40.6% at 1.61M. One seed and unequal budgets prevent a performance or sample-efficiency ranking.' 13 $C.White $ppAlignLeft $true $false 'Conclusion_text' '' | Out-Null
    Add-TextBox $slide ($p.X + 8) ($p.Y + 128) ($p.W - 16) 10 'REFERENCES' 11.5 $C.Navy $ppAlignLeft $true $false 'References_heading' '' | Out-Null
    $refs = @'
[1] Baisero et al. (2025). Fixing Incomplete Value Function Decomposition for MARL. arXiv:2505.10484.
[2] Yu et al. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. NeurIPS 35.
[3] Ellis et al. (2023). SMACv2: An Improved Benchmark for Cooperative MARL. NeurIPS 36.
[4] Baisero. pymarl2-qfix, commit 4470a04775ab4b1aeb4339dcaae6429013b17bb8.
'@
    Add-TextBox $slide ($p.X + 8) ($p.Y + 139) ($p.W - 16) 38 $refs 9.5 $C.Gray $ppAlignLeft $false $false 'References_text' 'References for Q+FIX, MAPPO, SMACv2, and the reference implementation.' | Out-Null

    # Slide notes preserve full provenance and the main interpretation caveat.
    $notesBody = $slide.NotesPage.Shapes.Placeholders.Item(2)
    $notesBody.TextFrame.TextRange.Text = @'
Notes

This poster reports two 500-episode greedy evaluations of frozen single-seed checkpoints. Q+FIX-sum used 5.45 times as many environment interactions as MAPPO, so the observed gap is descriptive rather than a matched-budget sample-efficiency estimate.

Sources

Q+FIX paper: https://arxiv.org/abs/2505.10484
MAPPO paper: https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html
SMACv2 paper: https://papers.neurips.cc/paper_files/paper/2023/hash/764c18ad230f9e7bf6a77ffc2312c55e-Abstract-Datasets_and_Benchmarks.html
QFIX code: https://github.com/abaisero/pymarl2-qfix/commit/4470a04775ab4b1aeb4339dcaae6429013b17bb8
Local evaluation JSONs: MARL/evaluation_results/poster
Local MAPPO metrics: MARL/checkpoints/mappo_new
'@
    $notesBody.TextFrame.TextRange.LanguageID = 1033

    if (Test-Path $draftPptx) { Remove-Item -LiteralPath $draftPptx -Force }
    $deck.SaveAs($draftPptx, $ppSaveAsOpenXMLPresentation)
}
finally {
    if ($deck) { try { $deck.Close() } catch {} }
    if ($ppt) { try { $ppt.Quit() } catch {} }
    foreach ($obj in @($slide, $deck, $ppt)) {
        if ($obj) { try { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($obj) } catch {} }
    }
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}

# Reopen the draft in PowerPoint, audit it, then save the separate final copy and exports.
$ppt = $null; $deck = $null; $slide = $null
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $ppt.DisplayAlerts = 1
    $deck = $ppt.Presentations.Open($draftPptx, $msoTrue, $msoFalse, $msoFalse)
    if ($deck.Slides.Count -ne 1) { throw 'Poster deck must contain exactly one slide.' }
    if ([Math]::Abs($deck.PageSetup.SlideWidth - $slideWidthPt) -gt 0.2 -or [Math]::Abs($deck.PageSetup.SlideHeight - $slideHeightPt) -gt 0.2) { throw 'Saved poster dimensions do not match 1188 x 840 mm.' }
    $slide = $deck.Slides.Item(1)
    $overflow = [System.Collections.Generic.List[object]]::new()
    foreach ($shape in @($slide.Shapes)) {
        if ($shape.HasTextFrame -and $shape.TextFrame2.HasText) {
            $tf = $shape.TextFrame2
            $availableHeight = $shape.Height - $tf.MarginTop - $tf.MarginBottom
            if ($tf.TextRange.BoundHeight -gt $availableHeight + 1.5) {
                $overflow.Add([pscustomobject]@{ name = $shape.Name; bound_height = [double]$tf.TextRange.BoundHeight; available_height = [double]$availableHeight; text = [string]$tf.TextRange.Text })
            }
        }
        if ($shape.Name -like 'DEBUG_*') { throw ('Debug shape remained in final deck: ' + $shape.Name) }
    }
    $audit = [ordered]@{
        slide_count = [int]$deck.Slides.Count
        slide_width_points = [double]$deck.PageSetup.SlideWidth
        slide_height_points = [double]$deck.PageSetup.SlideHeight
        shape_count = [int]$slide.Shapes.Count
        text_overflow_count = [int]$overflow.Count
        text_overflows = $overflow
        generated_utc = [DateTime]::UtcNow.ToString('o')
    }
    $audit | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $auditJson -Encoding UTF8
    if ($overflow.Count -gt 0) { throw ('Text overflow detected in ' + $overflow.Count + ' shape(s). See ' + $auditJson) }
    if (Test-Path $finalPptx) { Remove-Item -LiteralPath $finalPptx -Force }
    $deck.SaveCopyAs($finalPptx, $ppSaveAsOpenXMLPresentation)
    if (Test-Path $previewPng) { Remove-Item -LiteralPath $previewPng -Force }
    $slide.Export($previewPng, 'PNG', 4677, 3307)
    if (Test-Path $fullPdf) { Remove-Item -LiteralPath $fullPdf -Force }
    $deck.SaveAs($fullPdf, $ppSaveAsPDF)
}
finally {
    if ($deck) { try { $deck.Close() } catch {} }
    if ($ppt) { try { $ppt.Quit() } catch {} }
    foreach ($obj in @($slide, $deck, $ppt)) {
        if ($obj) { try { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($obj) } catch {} }
    }
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}

Write-Output ('PPTX=' + $finalPptx)
Write-Output ('PDF=' + $fullPdf)
Write-Output ('PREVIEW=' + $previewPng)
Write-Output ('AUDIT=' + $auditJson)
