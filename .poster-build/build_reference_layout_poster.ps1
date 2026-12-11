param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

# Reuse the audited PowerPoint COM helpers from the first poster build.  The
# HelpersOnly guard prevents that script from creating its former tiled layout.
. (Join-Path $PSScriptRoot 'build_poster.ps1') -ProjectRoot $ProjectRoot -HelpersOnly

$posterPptx = Join-Path $outputDir 'Eric_Chen_CS5180_MARL_Poster_Typography_Consistency_Revision.pptx'
$draftPptx = Join-Path $PSScriptRoot 'typography-consistency-draft.pptx'
$previewPng = Join-Path $PSScriptRoot 'typography-consistency-preview.png'
$auditJson = Join-Path $PSScriptRoot 'typography-consistency-powerpoint-audit.json'

$PaleGreen = Rgb 221 235 211
$PanelBorder = Rgb 170 184 162
$PanelNavy = Rgb 32 58 100
$BodyGray = Rgb 66 72 78
$SoftBlue = Rgb 235 244 249
$SoftOrange = Rgb 252 239 230
$SoftPurple = Rgb 249 238 245
$SoftGreen = Rgb 239 247 234
$SoftYellow = Rgb 255 248 219

function Add-SectionPanel {
    param(
        $Slide,
        [double]$X,
        [double]$Y,
        [double]$W,
        [double]$H,
        [string]$Title,
        [string]$Name,
        [double]$HeaderHeight = 15.0,
        [double]$HeaderFont = 28.0
    )
    Add-Rect $Slide $X $Y $W $H $C.White $PanelBorder 0.9 0 $false ($Name + '_panel') ($Title + ' section.') | Out-Null
    Add-Rect $Slide $X $Y $W $HeaderHeight $PanelNavy $PanelNavy 0 0 $false ($Name + '_header') | Out-Null
    Add-TextBox $Slide ($X + 2) ($Y + 0.5) ($W - 4) ($HeaderHeight - 1) $Title $HeaderFont $C.White $ppAlignCenter $false $false ($Name + '_title') ($Title + ' section heading.') $msoAnchorMiddle 0.3 | Out-Null
    return [pscustomobject]@{ X = $X + 8; Y = $Y + $HeaderHeight + 6; W = $W - 16; H = $H - $HeaderHeight - 12 }
}

function Add-NumberedObjective {
    param($Slide, [double]$X, [double]$Y, [double]$W, [string]$Number, [string]$Text, [int]$Color, [string]$Name)
    Add-CircleLabel $Slide ($X + 8) ($Y + 12) 16 $Color $Number 15 ($Name + '_number') | Out-Null
    Add-TextBox $Slide ($X + 20) $Y ($W - 20) 27 $Text 20 $BodyGray $ppAlignLeft $false $false ($Name + '_text') $Text $msoAnchorMiddle 0.5 | Out-Null
}

function Add-InfoBlock {
    param($Slide, [double]$X, [double]$Y, [double]$W, [double]$H, [string]$Title, [string]$Text, [int]$Accent, [int]$Fill, [string]$Name)
    Add-Rect $Slide $X $Y $W $H $Fill $PanelBorder 0.7 0 $false ($Name + '_box') | Out-Null
    Add-Rect $Slide $X $Y 3 $H $Accent $Accent 0 0 $false ($Name + '_accent') | Out-Null
    Add-TextBox $Slide ($X + 7) ($Y + 4) ($W - 12) 19 $Title 20 $Accent $ppAlignLeft $true $false ($Name + '_heading') $Title | Out-Null
    Add-TextBox $Slide ($X + 7) ($Y + 24) ($W - 12) ($H - 28) $Text 20 $BodyGray $ppAlignLeft $false $false ($Name + '_body') $Text | Out-Null
}

function Add-ConfidenceBandSteps {
    param(
        $Slide,
        [object[]]$Points,
        [double]$PlotX,
        [double]$PlotY,
        [double]$PlotW,
        [double]$PlotH,
        [double]$XMax,
        [double]$YMax,
        [int]$Color,
        [double]$BreakThreshold,
        [string]$Name
    )
    for ($i = 1; $i -lt $Points.Count; $i++) {
        $p0 = $Points[$i - 1]
        $p1 = $Points[$i]
        if (($p1.X - $p0.X) -gt $BreakThreshold) { continue }
        $midLow = 0.5 * ($p0.Low + $p1.Low)
        $midHigh = 0.5 * ($p0.High + $p1.High)
        $left = $PlotX + $PlotW * ($p0.X / $XMax)
        $right = $PlotX + $PlotW * ($p1.X / $XMax)
        $top = $PlotY + $PlotH * (1.0 - $midHigh / $YMax)
        $bottom = $PlotY + $PlotH * (1.0 - $midLow / $YMax)
        Add-Rect $Slide $left $top ([Math]::Max(0.2, $right - $left)) ([Math]::Max(0.2, $bottom - $top)) $Color $Color 0 0.76 $false ($Name + '_' + $i) 'Step-rendered 95% confidence band from the digitized paper curve.' | Out-Null
    }
}

function Get-InterpolatedCurveValue {
    param([object[]]$Points, [double]$TargetX)
    for ($i = 1; $i -lt $Points.Count; $i++) {
        $left = $Points[$i - 1]
        $right = $Points[$i]
        if ($TargetX -ge $left.X -and $TargetX -le $right.X) {
            $fraction = ($TargetX - $left.X) / ($right.X - $left.X)
            return [pscustomobject]@{
                X = $TargetX
                Y = $left.Y + $fraction * ($right.Y - $left.Y)
                Low = $left.Low + $fraction * ($right.Low - $left.Low)
                High = $left.High + $fraction * ($right.High - $left.High)
            }
        }
    }
    throw ('Target x value is outside the curve range: ' + $TargetX)
}

function Add-SeriesEx {
    param(
        $Slide,
        [object[]]$Points,
        [double]$PlotX,
        [double]$PlotY,
        [double]$PlotW,
        [double]$PlotH,
        [double]$XMax,
        [double]$YMax,
        [int]$Color,
        [double]$Weight,
        [double]$BreakThreshold,
        [bool]$Dashed,
        [string]$Name
    )
    for ($i = 1; $i -lt $Points.Count; $i++) {
        $p0 = $Points[$i - 1]
        $p1 = $Points[$i]
        if (($p1.X - $p0.X) -gt $BreakThreshold) { continue }
        $a = Convert-ToPlotPoint $p0.X $p0.Y $PlotX $PlotY $PlotW $PlotH $XMax $YMax
        $b = Convert-ToPlotPoint $p1.X $p1.Y $PlotX $PlotY $PlotW $PlotH $XMax $YMax
        Add-LineMm $Slide $a.X $a.Y $b.X $b.Y $Color $Weight $Dashed $false ($Name + '_' + $i) | Out-Null
    }
}

function Add-CompactResultTable {
    param($Slide, [double]$X, [double]$Y, [double]$W, [double]$H)
    $headers = @('Model', 'Environment steps', 'Wins', 'Win rate, Wilson 95% CI', 'Mean return, bootstrap 95% CI')
    $data = @(
        @('Q+FIX-sum', '8.80M', '367 / 500', '73.4% [69.4%, 77.1%]', '16.82 [16.42, 17.22]'),
        @('MAPPO v3', '1.61M', '203 / 500', '40.6% [36.4%, 45.0%]', '14.31 [13.71, 14.90]')
    )
    $shape = $Slide.Shapes.AddTable(3, 5, (MmToPt $X), (MmToPt $Y), (MmToPt $W), (MmToPt $H))
    $shape.Name = 'Frozen checkpoint evaluation table'
    $shape.Title = 'Frozen checkpoint evaluation table'
    $shape.AlternativeText = 'Editable comparison table for the frozen Q+FIX-sum and MAPPO v3 checkpoints.'
    $table = $shape.Table
    for ($colIndex = 1; $colIndex -le 5; $colIndex++) {
        $cell = $table.Cell(1, $colIndex).Shape
        $cell.Fill.ForeColor.RGB = $PanelNavy
        $cell.TextFrame2.TextRange.Text = $headers[$colIndex - 1]
        $cell.TextFrame2.TextRange.Font.Name = 'Arial'
        $cell.TextFrame2.TextRange.Font.Size = 20
        $cell.TextFrame2.TextRange.Font.Bold = $msoTrue
        $cell.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $C.White
        $cell.TextFrame2.TextRange.LanguageID = 1033
        $cell.TextFrame2.TextRange.ParagraphFormat.Alignment = $ppAlignCenter
        $cell.TextFrame2.VerticalAnchor = $msoAnchorMiddle
        $cell.TextFrame2.MarginLeft = MmToPt 0.7
        $cell.TextFrame2.MarginRight = MmToPt 0.7
        $cell.TextFrame2.MarginTop = MmToPt 0.4
        $cell.TextFrame2.MarginBottom = MmToPt 0.4
    }
    for ($r = 2; $r -le 3; $r++) {
        for ($colIndex = 1; $colIndex -le 5; $colIndex++) {
            $cell = $table.Cell($r, $colIndex).Shape
            $cell.Fill.ForeColor.RGB = $(if ($r -eq 2) { $SoftBlue } else { $SoftOrange })
            $cell.TextFrame2.TextRange.Text = $data[$r - 2][$colIndex - 1]
            $cell.TextFrame2.TextRange.Font.Name = 'Arial'
            $cell.TextFrame2.TextRange.Font.Size = 20
            $cell.TextFrame2.TextRange.Font.Bold = $(if ($colIndex -eq 1) { $msoTrue } else { $msoFalse })
            $cell.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $BodyGray
            $cell.TextFrame2.TextRange.LanguageID = 1033
            $cell.TextFrame2.TextRange.ParagraphFormat.Alignment = $(if ($colIndex -eq 1) { $ppAlignLeft } else { $ppAlignCenter })
            $cell.TextFrame2.VerticalAnchor = $msoAnchorMiddle
            $cell.TextFrame2.MarginLeft = MmToPt 0.7
            $cell.TextFrame2.MarginRight = MmToPt 0.7
            $cell.TextFrame2.MarginTop = MmToPt 0.4
            $cell.TextFrame2.MarginBottom = MmToPt 0.4
        }
    }
    $widths = @(0.15, 0.18, 0.13, 0.26, 0.28)
    for ($colIndex = 1; $colIndex -le 5; $colIndex++) { $table.Columns.Item($colIndex).Width = MmToPt ($W * $widths[$colIndex - 1]) }
    return $shape
}

function Add-LegendLine {
    param($Slide, [double]$X, [double]$Y, [int]$Color, [bool]$Dashed, [string]$Label, [string]$Name)
    Add-LineMm $Slide $X ($Y + 4) ($X + 15) ($Y + 4) $Color 2.3 $Dashed $false ($Name + '_line') | Out-Null
    Add-TextBox $Slide ($X + 18) $Y 80 12 $Label 15 $BodyGray $ppAlignLeft $false $false ($Name + '_text') $Label 1 0.2 | Out-Null
}

$paperWin = @(Import-Csv -Encoding UTF8 $winCurveCsvPath | ForEach-Object {
    [pscustomobject]@{
        X = [double]$_.environment_steps
        Y = 100.0 * [double]$_.paper_mean
        Low = 100.0 * [double]$_.paper_ci_low
        High = 100.0 * [double]$_.paper_ci_high
    }
})
$paperRet = @(Import-Csv -Encoding UTF8 $returnCurveCsvPath | ForEach-Object {
    [pscustomobject]@{
        X = [double]$_.environment_steps
        Y = [double]$_.paper_mean
        Low = [double]$_.paper_ci_low
        High = [double]$_.paper_ci_high
    }
})
if ($paperWin.Count -lt 20 -or $paperRet.Count -lt 20) { throw 'Q+FIX paper curve CSV is incomplete.' }
$matchedBudgetSteps = 1613489.0
$paperWinAtMatchedBudget = Get-InterpolatedCurveValue $paperWin $matchedBudgetSteps
$paperReturnAtMatchedBudget = Get-InterpolatedCurveValue $paperRet $matchedBudgetSteps

# Build mathematical Unicode at runtime so Windows PowerShell 5 can parse this
# UTF-8 source without depending on a byte-order mark.
$uMiddleDot = [char]0x00B7
$uApprox = [char]0x2248
$uLambda = [char]0x03BB
$uSigma = [char]0x03A3
$uEpsilon = [char]0x03B5
$uSubI = [char]0x1D62
$uSubT = [char]0x209C
$uSubO = [char]0x2092
$uMinus = [char]0x2212
$qTot = 'Q' + $uSubT + $uSubO + $uSubT
$qI = 'Q' + $uSubI
$aI = 'a' + $uSubI
$hI = 'h' + $uSubI
$advI = 'A' + $uSubI
$rT = 'r' + $uSubT
$advT = 'A' + $uSubT
$igmEquation = 'arg max over a  ' + $qTot + '(h,a) =`n(arg max over ' + $aI + '  ' + $qI + '(' + $hI + ',' + $aI + ')) for i = 1,...,n'
$qfixEquation = $qTot + ' = ' + $uSigma + $uSubI + $qI + ' + w(s,a) ' + $uMiddleDot + ' sg[' + $uSigma + $uSubI + $advI + '] + b(s)`n' + $advI + ' = ' + $qI + ' ' + $uMinus + ' max over ' + $aI + ' ' + $qI
$qfixStructureText = 'Structure: w(s,a) > ' + $uMinus + '1 keeps the effective advantage coefficient positive. Here s is the centralized mixer state, and sg[' + $uMiddleDot + '] stops gradients through the summed advantages.'
$ppoEquation = 'Lclip = E[min(' + $rT + $advT + ',`nclip(' + $rT + ', 1 ' + $uMinus + ' ' + $uEpsilon + ', 1 + ' + $uEpsilon + ')' + $advT + ')]'

$v1Win = @(Read-Metrics $v1Metrics 'recent_win_rate' | ForEach-Object { [pscustomobject]@{ X = $_.X; Y = 100.0 * $_.Y } })
$v2Win = @(Read-Metrics $v2Metrics 'recent_win_rate' | ForEach-Object { [pscustomobject]@{ X = $_.X; Y = 100.0 * $_.Y } })
$v3Win = @(Read-Metrics $v3Metrics 'recent_win_rate' | ForEach-Object { [pscustomobject]@{ X = $_.X; Y = 100.0 * $_.Y } })
$v1Ret = @(Read-Metrics $v1Metrics 'recent_mean_return')
$v2Ret = @(Read-Metrics $v2Metrics 'recent_mean_return')
$v3Ret = @(Read-Metrics $v3Metrics 'recent_mean_return')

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
    $slide.Background.Fill.ForeColor.RGB = $PaleGreen

    # Full-width traditional academic poster header.
    Add-Rect $slide 0 0 1188 88 $PanelNavy $PanelNavy 0 0 $false 'Header_background' 'Dark navy poster header.' | Out-Null
    Add-TextBox $slide 28 2 1132 34 'IGM VALUE FACTORIZATION VS. POLICY OPTIMIZATION IN SMACv2' 80 $C.White $ppAlignCenter $true $false 'Poster_title' 'Poster title.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide 28 37 1132 18 'Reproducing Q+FIX-sum and Recurrent MAPPO' 32 $C.White $ppAlignCenter $false $false 'Poster_subtitle' 'Poster subtitle.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide 28 57 1132 12 'Eric Chen    chen.zeyu@northeastern.edu' 22 $C.White $ppAlignCenter $true $false 'Author_line' 'Author and email.' $msoAnchorMiddle 0.1 | Out-Null
    Add-TextBox $slide 28 71 1132 10 'CS 5180: Reinforcement Learning and Sequential Decision Making    Fall 2026    Instructor: Robert Platt' 19.5 $C.White $ppAlignCenter $false $false 'Course_line' 'Course, semester, and instructor.' $msoAnchorMiddle 0.1 | Out-Null

    # Introduction.
    $intro = Add-SectionPanel $slide 8 96 658 119 'Introduction' 'Introduction'
    Add-TextBox $slide $intro.X $intro.Y $intro.W 43 'Cooperative multi-agent reinforcement learning coordinates agents that observe only part of the environment. Q+FIX-sum learns a structured joint action value that preserves decentralized greedy action selection. MAPPO directly optimizes decentralized recurrent policies and trains them with a centralized critic.' 20 $BodyGray $ppAlignLeft $false $false 'Introduction_body' 'Background and comparison framing.' | Out-Null
    Add-Rect $slide $intro.X ($intro.Y + 46) $intro.W 43 $SoftGreen $C.Green 0.8 0 $false 'Research_question_box' | Out-Null
    Add-TextBox $slide ($intro.X + 6) ($intro.Y + 50) ($intro.W - 12) 10 'RESEARCH QUESTION' 20 $BodyGray $ppAlignLeft $true $false 'Research_question_label' 'Research question label.' | Out-Null
    Add-TextBox $slide ($intro.X + 6) ($intro.Y + 60) ($intro.W - 12) 22 'On the same SMACv2 Terran 5v5 task, how do Q+FIX-sum and recurrent MAPPO differ in environment-step efficiency, training stability, and greedy win rate?' 20 $BodyGray $ppAlignLeft $false $false 'Research_question' 'Primary research question.' | Out-Null

    # Objectives.
    $objectives = Add-SectionPanel $slide 8 222 394 68 'Objectives' 'Objectives' 15 28
    Add-NumberedObjective $slide $objectives.X ($objectives.Y + 2) 183 '1' 'Reproduce Q+FIX-sum and implement recurrent MAPPO in the same SMACv2 environment.' $C.Blue 'Objective_1'
    Add-NumberedObjective $slide ($objectives.X + 194) ($objectives.Y + 2) 183 '2' 'Compare their objectives, coordination assumptions, stability, budgets, and frozen-checkpoint results.' $C.Orange 'Objective_2'

    # SMACv2 screenshot.
    $shot = Add-SectionPanel $slide 408 222 258 233 'SMACv2 episode' 'Screenshot' 15 28
    Add-PictureContained $slide $screenshotPath ($shot.X + 2) ($shot.Y + 1) ($shot.W - 4) 174 'SMACv2_battle_screenshot' 'SMACv2 Terran 5v5 battle screenshot from the local implementation with a debugging overlay.' | Out-Null
    Add-TextBox $slide ($shot.X + 4) ($shot.Y + 177) ($shot.W - 8) 22 'Live local episode from the shared Terran 5v5 benchmark.' 15 $C.Gray $ppAlignCenter $false $true 'Screenshot_caption' 'Screenshot caption.' $msoAnchorMiddle 0.3 | Out-Null

    # Benchmark panel with native table and an editable CTDE sketch.
    $benchmark = Add-SectionPanel $slide 8 297 394 158 'Benchmark and experimental setup' 'Benchmark' 15 28
    $benchmarkRows = @(
        [pscustomobject]@{ Key = 'Scenario'; Value = '10gen_terran, Terran 5v5, difficulty 7' },
        [pscustomobject]@{ Key = 'Agents and inputs'; Value = '5 agents, obs 82, state 120' },
        [pscustomobject]@{ Key = 'Actions and reward'; Value = '11 discrete actions, dense positive reward' },
        [pscustomobject]@{ Key = 'Horizon and seeds'; Value = '200 steps, one training seed each' },
        [pscustomobject]@{ Key = 'Frozen budgets'; Value = 'Q+FIX 8.80M, MAPPO 1.61M steps' },
        [pscustomobject]@{ Key = 'Final evaluation'; Value = '500 greedy episodes, seed 10001' }
    )
    Add-KeyValueTable $slide $benchmark.X $benchmark.Y 201 120 $benchmarkRows 'Editable SMACv2 configuration table' 20 | Out-Null
    Add-TextBox $slide ($benchmark.X + 205) $benchmark.Y 173 19 'CENTRALIZED TRAINING, DECENTRALIZED EXECUTION' 20 $PanelNavy $ppAlignCenter $true $false 'CTDE_heading' 'CTDE diagram heading.' | Out-Null
    Add-Rect $slide ($benchmark.X + 232) ($benchmark.Y + 22) 124 31 $SoftGreen $C.Green 0.8 0 $false 'Central_information' | Out-Null
    Add-TextBox $slide ($benchmark.X + 236) ($benchmark.Y + 26) 116 23 'Global state + team reward`nused only during training' 20 $BodyGray $ppAlignCenter $false $false 'Central_information_text' 'Centralized training information.' $msoAnchorMiddle 0.2 | Out-Null
    for ($i = 0; $i -lt 5; $i++) {
        $agentX = $benchmark.X + 213 + 31 * $i
        Add-LineMm $slide ($benchmark.X + 294) ($benchmark.Y + 53) ($agentX + 13.5) ($benchmark.Y + 72) $C.Green 1.1 $false $true ('CTDE_arrow_' + $i) | Out-Null
        Add-Rect $slide $agentX ($benchmark.Y + 72) 27 26 $C.White $C.Blue 1.0 0 $false ('Agent_box_' + $i) | Out-Null
        Add-TextBox $slide ($agentX + 1) ($benchmark.Y + 78) 25 14 ('Agent ' + ($i + 1)) 15 $BodyGray $ppAlignCenter $true $false ('Agent_text_' + $i) ('Agent ' + ($i + 1) + ' local policy.') $msoAnchorMiddle 0.1 | Out-Null
    }
    Add-TextBox $slide ($benchmark.X + 205) ($benchmark.Y + 105) 173 15 'Five agents act from local histories.' 15 $C.Gray $ppAlignCenter $false $true 'CTDE_caption' 'CTDE caption.' | Out-Null

    # Methods panel.
    $methods = Add-SectionPanel $slide 8 462 520 293 'Methods' 'Methods' 15 28
    Add-Rect $slide $methods.X $methods.Y 244 28 $SoftBlue $C.Blue 0.8 0 $false 'QFIX_method_header' | Out-Null
    Add-TextBox $slide ($methods.X + 5) ($methods.Y + 4) 234 19 'Q+FIX-sum: IGM value factorization' 20 $C.Blue $ppAlignCenter $true $false 'QFIX_method_title' 'Q+FIX-sum method title.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide $methods.X ($methods.Y + 35) 244 33 $igmEquation 20 $PanelNavy $ppAlignCenter $true $false 'IGM_equation' 'Individual-global-max equation.' $msoAnchorMiddle 0.4 | Out-Null
    Add-TextBox $slide $methods.X ($methods.Y + 72) 244 50 $qfixEquation 20 $BodyGray $ppAlignCenter $false $false 'QFIX_equation' 'Q+FIX-sum joint value equation. sg denotes stop-gradient.' $msoAnchorMiddle 0.4 | Out-Null
    Add-BulletList $slide ($methods.X + 2) ($methods.Y + 128) 240 @(
        ('Off-policy TD(' + $uLambda + ') regression uses complete replay episodes and target networks.'),
        'The constraint w(s,a) > -1 keeps the effective advantage coefficient positive. The mixer uses centralized state. sg[.] blocks gradients through the summed advantages.',
        'Each recurrent utility acts from local history. The centralized state is training-only.'
    ) 20 $BodyGray $C.Blue 31 'QFIX_method_points'

    $mappoX = $methods.X + 258
    Add-Rect $slide $mappoX $methods.Y 244 28 $SoftOrange $C.Orange 0.8 0 $false 'MAPPO_method_header' | Out-Null
    Add-TextBox $slide ($mappoX + 5) ($methods.Y + 4) 234 19 'Recurrent MAPPO: direct policy optimization' 20 $C.Orange $ppAlignCenter $true $false 'MAPPO_method_title' 'Recurrent MAPPO method title.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide $mappoX ($methods.Y + 35) 244 50 $ppoEquation 20 $PanelNavy $ppAlignCenter $true $false 'PPO_equation' 'Clipped PPO objective.' $msoAnchorMiddle 0.4 | Out-Null
    Add-Rect $slide ($mappoX + 10) ($methods.Y + 94) 101 33 $SoftOrange $C.Orange 0.8 0 $false 'Actor_box' | Out-Null
    Add-TextBox $slide ($mappoX + 14) ($methods.Y + 99) 93 22 'Shared GRU actor`nlocal input' 20 $BodyGray $ppAlignCenter $true $false 'Actor_box_text' 'Shared recurrent actor.' $msoAnchorMiddle 0.2 | Out-Null
    Add-Rect $slide ($mappoX + 133) ($methods.Y + 94) 101 33 $SoftGreen $C.Green 0.8 0 $false 'Critic_box' | Out-Null
    Add-TextBox $slide ($mappoX + 137) ($methods.Y + 99) 93 22 'Agent-specific critic`ncentral input' 20 $BodyGray $ppAlignCenter $true $false 'Critic_box_text' 'Centralized critic.' $msoAnchorMiddle 0.2 | Out-Null
    Add-LineMm $slide ($mappoX + 111) ($methods.Y + 110) ($mappoX + 133) ($methods.Y + 110) $PanelNavy 1.2 $false $true 'Actor_critic_link' | Out-Null
    Add-BulletList $slide ($mappoX + 2) ($methods.Y + 136) 240 @(
        'On-policy PPO clips probability ratios and uses GAE from the centralized critic.',
        'MAPPO has no IGM constraint. Team trajectories and the centralized critic train one shared actor.',
        'Execution: the actor uses local observation, previous action, agent ID, and hidden state. The critic is training-only.'
    ) 20 $BodyGray $C.Orange 31 'MAPPO_method_points'

    Add-Rect $slide $methods.X ($methods.Y + 231) $methods.W 31 $C.LighterGray $PanelBorder 0.6 0 $false 'Shared_CTDE_strip' | Out-Null
    Add-TextBox $slide ($methods.X + 8) ($methods.Y + 234) 76 25 'KEY DIFFERENCE' 20 $BodyGray $ppAlignLeft $true $false 'Shared_CTDE_label' 'Key difference label.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide ($methods.X + 88) ($methods.Y + 234) ($methods.W - 96) 25 'Q+FIX constrains the joint value so decentralized greedy actions remain globally consistent. MAPPO has no IGM constraint and removes the centralized critic during execution.' 20 $BodyGray $ppAlignLeft $false $false 'Shared_CTDE_text' 'Direct comparison of the methods.' $msoAnchorMiddle 0.2 | Out-Null

    # Narrow implementation column, mirroring the reference poster's photo strip.
    $implementation = Add-SectionPanel $slide 534 462 132 293 'MAPPO implementation' 'Implementation' 15 28
    Add-InfoBlock $slide $implementation.X $implementation.Y $implementation.W 62 'Recurrent networks' 'Shared GRU policies carry local history. Agent IDs distinguish roles.' $C.Blue $SoftBlue 'Impl_recurrent'
    Add-InfoBlock $slide $implementation.X ($implementation.Y + 65) $implementation.W 63 'Value normalization' 'Debiased EMA ValueNorm rescales targets while preserving the critic''s represented value.' $C.Purple $SoftPurple 'Impl_valuenorm'
    Add-InfoBlock $slide $implementation.X ($implementation.Y + 134) $implementation.W 65 'Death-aware masks' 'Dead agents leave policy loss. Valid post-death targets still train the critic and ValueNorm.' $C.Orange $SoftOrange 'Impl_masks'
    Add-InfoBlock $slide $implementation.X ($implementation.Y + 205) $implementation.W 61 'Rollout size' 'Each MAPPO update uses at least 3,200 transitions from complete episodes.' $C.Green $SoftGreen 'Impl_rollout_size'

    # Uncertainty and evaluation protocol.
    $analyses = Add-SectionPanel $slide 672 202 508 86 'Uncertainty reporting' 'Analyses' 15 28
    Add-TextBox $slide $analyses.X $analyses.Y 238 10 'TRAINING EVIDENCE' 20 $BodyGray $ppAlignLeft $true $false 'Training_evidence_label' 'Training-evidence label.' | Out-Null
    Add-TextBox $slide $analyses.X ($analyses.Y + 10) 238 27 'Q+FIX paper curves show the five-seed mean with bootstrapped 95% confidence bands. Local MAPPO curves show trailing-100-episode statistics.' 20 $BodyGray $ppAlignLeft $false $false 'Training_evidence' 'Training-evidence sources.' | Out-Null
    Add-TextBox $slide ($analyses.X + 254) $analyses.Y 238 10 'FROZEN EVALUATION' 20 $BodyGray $ppAlignLeft $true $false 'Frozen_evaluation_label' 'Frozen-evaluation label.' | Out-Null
    Add-TextBox $slide ($analyses.X + 254) ($analyses.Y + 10) 238 27 'Each checkpoint ran 500 greedy episodes. Wilson intervals cover win rate. A seeded bootstrap covers mean episode return.' 20 $BodyGray $ppAlignLeft $false $false 'Frozen_evaluation' 'Frozen-checkpoint evaluation protocol.' | Out-Null
    Add-Rect $slide $analyses.X ($analyses.Y + 38) $analyses.W 21 $SoftYellow $C.Gold 0.7 0 $false 'Uncertainty_note_box' | Out-Null
    Add-TextBox $slide ($analyses.X + 4) ($analyses.Y + 39.5) 82 18 'UNCERTAINTY' 20 $BodyGray $ppAlignLeft $true $false 'Uncertainty_note_label' 'Uncertainty note label.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide ($analyses.X + 90) ($analyses.Y + 39.5) ($analyses.W - 94) 18 'Paper bands summarize five-seed training variation. Local intervals summarize 500 episodes from one frozen checkpoint.' 20 $BodyGray $ppAlignLeft $false $false 'Uncertainty_note' 'The paper and local intervals describe different sources of uncertainty.' $msoAnchorMiddle 0.2 | Out-Null

    $keyResults = Add-SectionPanel $slide 672 96 508 99 'Key results' 'Key_results' 15 28
    Add-Rect $slide $keyResults.X $keyResults.Y 150 45 $SoftBlue $C.Blue 0.7 0 $false 'KPI_QFIX_box' | Out-Null
    Add-TextBox $slide ($keyResults.X + 3) ($keyResults.Y + 1) 144 27 '73.4%' 54 $C.Blue $ppAlignCenter $true $false 'KPI_QFIX_value' 'Q+FIX frozen-checkpoint win rate.' $msoAnchorMiddle 0.1 | Out-Null
    Add-TextBox $slide ($keyResults.X + 3) ($keyResults.Y + 29) 144 13 'Q+FIX frozen at 8.80M steps' 15 $BodyGray $ppAlignCenter $true $false 'KPI_QFIX_label' 'Q+FIX frozen-checkpoint budget.' $msoAnchorMiddle 0.1 | Out-Null
    Add-Rect $slide ($keyResults.X + 164) $keyResults.Y 150 45 $SoftOrange $C.Orange 0.7 0 $false 'KPI_MAPPO_box' | Out-Null
    Add-TextBox $slide ($keyResults.X + 167) ($keyResults.Y + 1) 144 27 '40.6%' 54 $C.Orange $ppAlignCenter $true $false 'KPI_MAPPO_value' 'MAPPO frozen-checkpoint win rate.' $msoAnchorMiddle 0.1 | Out-Null
    Add-TextBox $slide ($keyResults.X + 167) ($keyResults.Y + 29) 144 13 'MAPPO frozen at 1.61M steps' 15 $BodyGray $ppAlignCenter $true $false 'KPI_MAPPO_label' 'MAPPO frozen-checkpoint budget.' $msoAnchorMiddle 0.1 | Out-Null
    Add-Rect $slide ($keyResults.X + 328) $keyResults.Y 164 45 $SoftGreen $C.Green 0.7 0 $false 'KPI_matched_box' | Out-Null
    Add-TextBox $slide ($keyResults.X + 331) ($keyResults.Y + 1) 158 27 ([string]$uApprox + '9.7 points') 50 $C.Green $ppAlignCenter $true $false 'KPI_matched_value' 'Approximate same-budget win-rate gap.' $msoAnchorMiddle 0.1 | Out-Null
    Add-TextBox $slide ($keyResults.X + 331) ($keyResults.Y + 29) 158 13 'approx. paper-curve gap at 1.61M steps' 15 $BodyGray $ppAlignCenter $true $false 'KPI_matched_label' 'Approximate mixed-protocol paper-curve comparison label.' $msoAnchorMiddle 0.1 | Out-Null
    Add-TextBox $slide $keyResults.X ($keyResults.Y + 49) $keyResults.W 21 'At 1.61M steps, Q+FIX paper mean: 50.3% win rate, 14.27 return. Local MAPPO: 40.6%, 14.31. The paper uses five training seeds. MAPPO is one frozen checkpoint over 500 episodes.' 15 $BodyGray $ppAlignLeft $false $false 'Matched_budget_note' 'Approximate matched-budget comparison and protocol qualifier.' $msoAnchorMiddle 0.2 | Out-Null

    # Main frozen-checkpoint results with editable vector curves and a native table.
    $results = Add-SectionPanel $slide 672 295 508 256 'Learning curves and evaluation' 'Results' 15 28
    Add-TextBox $slide ($results.X + 2) ($results.Y - 1) 224 12 'Greedy win rate versus environment steps' 20 $PanelNavy $ppAlignCenter $true $false 'Win_plot_title' 'Win-rate plot title.' | Out-Null
    Add-TextBox $slide ($results.X + 254) ($results.Y - 1) 224 12 'Mean episode return versus environment steps' 20 $PanelNavy $ppAlignCenter $true $false 'Return_plot_title' 'Return plot title.' | Out-Null
    $winPX = $results.X + 20; $winPY = $results.Y + 22; $winPW = 196; $winPH = 78
    $retPX = $results.X + 272; $retPY = $results.Y + 22; $retPW = 196; $retPH = 78
    Add-Axes $slide $winPX $winPY $winPW $winPH 10000000 100 'Win rate (%)' 'Steps (millions)' @(0, 5000000, 10000000) @(0, 50, 100) 'Win_plot' 15 15
    Add-ConfidenceBandSteps $slide $paperWin $winPX $winPY $winPW $winPH 10000000 100 $C.Blue 200000 'Paper_win_95CI'
    Add-SeriesEx $slide $paperWin $winPX $winPY $winPW $winPH 10000000 100 $C.Blue 1.7 200000 $false 'Paper_win_curve'
    Add-IntervalWhisker $slide 8796203 73.4 69.36 77.08 $winPX $winPY $winPW $winPH 10000000 100 $C.Blue 'Local_QFIX_win' 4.0
    Add-IntervalWhisker $slide 1613489 40.6 36.38 44.96 $winPX $winPY $winPW $winPH 10000000 100 $C.Orange 'Local_MAPPO_win' 4.0
    Add-TextBox $slide ($winPX + 96) ($winPY + 1) 96 12 'Paper mean + 95% CI' 15 $C.Blue $ppAlignRight $true $false 'Paper_win_label' 'Q+FIX paper mean and 95% confidence band label.' 1 0.1 | Out-Null
    Add-TextBox $slide ($winPX + 106) ($winPY + 30) 86 12 'Q+FIX local 73.4%' 15 $C.Blue $ppAlignRight $true $false 'Local_QFIX_win_label' 'Local Q+FIX evaluation label.' 1 0.1 | Out-Null
    Add-TextBox $slide ($winPX + 40) ($winPY + 44) 98 12 'MAPPO local 40.6%' 15 $C.Orange $ppAlignLeft $true $false 'Local_MAPPO_win_label' 'Local MAPPO evaluation label.' 1 0.1 | Out-Null

    Add-Axes $slide $retPX $retPY $retPW $retPH 10000000 25 'Mean return' 'Steps (millions)' @(0, 5000000, 10000000) @(0, 10, 20) 'Return_plot' 15 15
    Add-ConfidenceBandSteps $slide $paperRet $retPX $retPY $retPW $retPH 10000000 25 $C.Blue 200000 'Paper_return_95CI'
    Add-SeriesEx $slide $paperRet $retPX $retPY $retPW $retPH 10000000 25 $C.Blue 1.7 200000 $false 'Paper_return_curve'
    Add-IntervalWhisker $slide 8796203 16.820 16.420 17.215 $retPX $retPY $retPW $retPH 10000000 25 $C.Blue 'Local_QFIX_return' 4.0
    Add-IntervalWhisker $slide 1613489 14.313 13.713 14.899 $retPX $retPY $retPW $retPH 10000000 25 $C.Orange 'Local_MAPPO_return' 4.0
    Add-TextBox $slide ($retPX + 94) ($retPY + 1) 98 12 'Paper mean + 95% CI' 15 $C.Blue $ppAlignRight $true $false 'Paper_return_label' 'Q+FIX paper mean and 95% confidence band label.' 1 0.1 | Out-Null
    Add-TextBox $slide ($retPX + 106) ($retPY + 35) 86 12 'Q+FIX local 16.82' 15 $C.Blue $ppAlignRight $true $false 'Local_QFIX_return_label' 'Local Q+FIX return label.' 1 0.1 | Out-Null
    Add-TextBox $slide ($retPX + 42) ($retPY + 36) 94 12 'MAPPO local 14.31' 15 $C.Orange $ppAlignLeft $true $false 'Local_MAPPO_return_label' 'Local MAPPO return label.' 1 0.1 | Out-Null

    Add-CompactResultTable $slide ($results.X + 2) ($results.Y + 124) ($results.W - 4) 57 | Out-Null
    Add-Rect $slide ($results.X + 2) ($results.Y + 188) ($results.W - 4) 36 $SoftYellow $C.Gold 0.8 0 $false 'Budget_warning_box' | Out-Null
    Add-TextBox $slide ($results.X + 9) ($results.Y + 191) 150 30 'DIFFERENT TRAINING BUDGETS' 20 $BodyGray $ppAlignLeft $true $false 'Budget_warning_label' 'Training-budget warning label.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide ($results.X + 165) ($results.Y + 191) ($results.W - 174) 30 'Q+FIX won 32.8 percentage points more episodes but used 5.45 times more steps. Mean return differed by only 2.51, so dense reward did not track victory exactly. Local Q+FIX matched the paper curve near 8.80M steps.' 20 $BodyGray $ppAlignLeft $false $false 'Budget_warning_text' 'Interpretation of frozen-checkpoint results, budgets, and the return versus win-rate mismatch.' $msoAnchorMiddle 0.2 | Out-Null

    # Training stability comparison.
    $stability = Add-SectionPanel $slide 672 558 331 197 'Training stability comparison' 'Stability' 15 28
    Add-TextBox $slide $stability.X ($stability.Y - 1) 142 12 'Rolling win rate' 20 $PanelNavy $ppAlignCenter $true $false 'Stability_win_title' 'Rolling win-rate plot title.' | Out-Null
    Add-TextBox $slide ($stability.X + 163) ($stability.Y - 1) 142 12 'Rolling mean return' 20 $PanelNavy $ppAlignCenter $true $false 'Stability_return_title' 'Rolling-return plot title.' | Out-Null
    $sWinX = $stability.X + 18; $sWinY = $stability.Y + 22; $sWinW = 126; $sWinH = 88
    $sRetX = $stability.X + 180; $sRetY = $stability.Y + 22; $sRetW = 126; $sRetH = 88
    Add-Axes $slide $sWinX $sWinY $sWinW $sWinH 2200000 60 'Win rate (%)' 'Steps (millions)' @(0, 1100000, 2200000) @(0, 25, 50) 'Stability_win' 15 15
    Add-SeriesEx $slide $v1Win $sWinX $sWinY $sWinW $sWinH 2200000 60 $C.Gray 1.1 10000 $true 'v1_win'
    Add-SeriesEx $slide $v2Win $sWinX $sWinY $sWinW $sWinH 2200000 60 $C.Purple 1.4 10000 $false 'v2_win'
    Add-SeriesEx $slide $v3Win $sWinX $sWinY $sWinW $sWinH 2200000 60 $C.Orange 1.8 50000 $false 'v3_win'
    Add-Axes $slide $sRetX $sRetY $sRetW $sRetH 2200000 22 'Mean return' 'Steps (millions)' @(0, 1100000, 2200000) @(0, 10, 20) 'Stability_return' 15 15
    Add-SeriesEx $slide $v1Ret $sRetX $sRetY $sRetW $sRetH 2200000 22 $C.Gray 1.1 10000 $true 'v1_return'
    Add-SeriesEx $slide $v2Ret $sRetX $sRetY $sRetW $sRetH 2200000 22 $C.Purple 1.4 10000 $false 'v2_return'
    Add-SeriesEx $slide $v3Ret $sRetX $sRetY $sRetW $sRetH 2200000 22 $C.Orange 1.8 50000 $false 'v3_return'
    Add-LegendLine $slide ($stability.X + 8) ($stability.Y + 138) $C.Gray $true 'v1: unstable critic' 'Legend_v1'
    Add-LegendLine $slide ($stability.X + 111) ($stability.Y + 138) $C.Purple $false 'v2: 54% peak, later collapse' 'Legend_v2'
    Add-LegendLine $slide ($stability.X + 214) ($stability.Y + 138) $C.Orange $false 'v3: split masks, EMA ValueNorm' 'Legend_v3'
    Add-TextBox $slide $stability.X ($stability.Y + 157) $stability.W 12 'Q+FIX rises smoothly with a narrow five-seed confidence band. MAPPO is most stable after the v3 fixes.' 15 $BodyGray $ppAlignLeft $false $false 'Stability_comparison_note' 'Comparison of Q+FIX and MAPPO training stability.' | Out-Null

    # Implications panel.
    $implications = Add-SectionPanel $slide 1010 558 170 197 'Implications' 'Implications' 15 28
    Add-BulletList $slide $implications.X $implications.Y $implications.W @(
        'Dense return credits damage and eliminations. Win rate counts completed victories.',
        'At 1.61M steps, the Q+FIX paper curve was about 9.7 percentage points above the local MAPPO evaluation. Return point estimates were nearly equal.'
    ) 20 $BodyGray $PanelNavy 48 'Implication_points'
    Add-Rect $slide $implications.X ($implications.Y + 106) $implications.W 59 $SoftOrange $C.Orange 0.8 0 $false 'Metric_mismatch_box' | Out-Null
    Add-TextBox $slide ($implications.X + 5) ($implications.Y + 111) ($implications.W - 10) 14 'MAPPO v3 rolling statistics' 20 $C.Orange $ppAlignLeft $true $false 'Metric_mismatch_label' 'MAPPO v3 rolling-statistics label.' $msoAnchorMiddle 0.2 | Out-Null
    Add-TextBox $slide ($implications.X + 5) ($implications.Y + 126) ($implications.W - 10) 30 'Updates 250 to 260`nReturn: 8.8 to 11.5`nWin rate: 27% to 16%' 20 $C.Orange $ppAlignLeft $false $false 'Metric_mismatch_text' 'MAPPO v3 example where rolling return rose while rolling win rate fell.' $msoAnchorMiddle 0.2 | Out-Null

    # Bottom row: conclusion, limitations, and references.
    $conclusion = Add-SectionPanel $slide 8 763 580 69 'Conclusion' 'Conclusion' 15 28
    Add-TextBox $slide $conclusion.X $conclusion.Y $conclusion.W 10 'BOTH METHODS DEFEATED THE BUILT-IN AI' 20 $BodyGray $ppAlignLeft $true $false 'Conclusion_label' 'Conclusion takeaway.' | Out-Null
    Add-TextBox $slide $conclusion.X ($conclusion.Y + 11) $conclusion.W 29 'Q+FIX-sum reached 73.4% at 8.80M steps. Recurrent MAPPO reached 40.6% at 1.61M. At 1.61M steps, return estimates were nearly equal, but the Q+FIX paper curve was about 9.7 points above the local MAPPO evaluation.' 20 $BodyGray $ppAlignLeft $false $false 'Conclusion_text' 'Evidence-based conclusion from frozen and approximate matched-budget results.' | Out-Null

    $limitations = Add-SectionPanel $slide 594 763 350 69 'Limitations and next steps' 'Limitations' 15 28
    Add-BulletList $slide $limitations.X $limitations.Y $limitations.W @(
        'One local training seed per method.',
        'Runs froze at different stop points: Q+FIX 8.80M steps, MAPPO 1.61M.',
        'The 1.61M readout mixes the paper training curve with one local frozen evaluation.',
        'Local Q+FIX history is incomplete. Next: matched budgets, 3 to 5 seeds, more scenarios.'
    ) 20 $BodyGray $PanelNavy 9.8 'Limitations_points'

    $references = Add-SectionPanel $slide 950 763 230 69 'References' 'References' 15 28
    Add-TextBox $slide $references.X $references.Y $references.W 10.5 '[1] Baisero et al. (2026), Fixing Incomplete Value Function Decomposition, RLJ 7.' 15 $C.Gray $ppAlignLeft $false $false 'Reference_1' 'Q+FIX paper reference.' | Out-Null
    Add-TextBox $slide $references.X ($references.Y + 10.5) $references.W 10.5 '[2] Yu et al. (2022), The Surprising Effectiveness of PPO, NeurIPS 35.' 15 $C.Gray $ppAlignLeft $false $false 'Reference_2' 'MAPPO paper reference.' | Out-Null
    Add-TextBox $slide $references.X ($references.Y + 21) $references.W 10.5 '[3] Ellis et al. (2023), SMACv2, NeurIPS 36.' 15 $C.Gray $ppAlignLeft $false $false 'Reference_3' 'SMACv2 paper reference.' | Out-Null
    Add-TextBox $slide $references.X ($references.Y + 31.5) $references.W 10.5 '[4] Baisero, pymarl2-qfix, commit 4470a04.' 15 $C.Gray $ppAlignLeft $false $false 'Reference_4' 'QFIX implementation reference.' | Out-Null

    # Speaker notes preserve full provenance without adding another poster page.
    $notesBody = $slide.NotesPage.Shapes.Placeholders.Item(2)
    $notesBody.TextFrame.TextRange.Text = @'
Notes

This is one editable 1188 x 840 mm PowerPoint poster. It reports two 500-episode greedy evaluations of frozen single-seed checkpoints and an approximate matched-budget readout from the digitized Q+FIX paper curve.

At 1,613,489 environment steps, linear interpolation between the 1.6M and 1.7M paper-curve samples gives Q+FIX win rate 50.3237% with 95% CI [44.7513%, 54.6048%] and return 14.2682 with 95% CI [13.8193, 14.7350]. Local MAPPO evaluation at that step count gives 40.6% win rate and 14.313 mean return. The Q+FIX paper curve summarizes five training seeds. The local MAPPO point summarizes 500 evaluation episodes from one frozen checkpoint.

Sources

Q+FIX paper and RLJ 2026 citation: https://rlj.cs.umass.edu/2026/papers/Paper121.html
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

# Reopen in PowerPoint, verify the physical canvas and text bounds, then export
# a private preview and the final editable copy.
$ppt = $null
$deck = $null
$slide = $null
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $ppt.DisplayAlerts = 1
    $deck = $ppt.Presentations.Open($draftPptx, $msoTrue, $msoFalse, $msoFalse)
    if ($deck.Slides.Count -ne 1) { throw 'Poster deck must contain exactly one slide.' }
    if ([Math]::Abs($deck.PageSetup.SlideWidth - $slideWidthPt) -gt 0.2 -or [Math]::Abs($deck.PageSetup.SlideHeight - $slideHeightPt) -gt 0.2) {
        throw 'Saved poster dimensions do not match 1188 x 840 mm.'
    }
    $slide = $deck.Slides.Item(1)
    $overflow = [System.Collections.Generic.List[object]]::new()
    foreach ($shape in @($slide.Shapes)) {
        if ($shape.HasTextFrame -and $shape.TextFrame2.HasText) {
            $tf = $shape.TextFrame2
            $availableHeight = $shape.Height - $tf.MarginTop - $tf.MarginBottom
            if ($tf.TextRange.BoundHeight -gt $availableHeight + 1.5) {
                $overflow.Add([pscustomobject]@{
                    name = [string]$shape.Name
                    bound_height = [double]$tf.TextRange.BoundHeight
                    available_height = [double]$availableHeight
                    text = [string]$tf.TextRange.Text
                })
            }
        }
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

    if (Test-Path $posterPptx) { Remove-Item -LiteralPath $posterPptx -Force }
    $deck.SaveCopyAs($posterPptx, $ppSaveAsOpenXMLPresentation)
    if (Test-Path $previewPng) { Remove-Item -LiteralPath $previewPng -Force }
    $slide.Export($previewPng, 'PNG', 4677, 3307)
}
finally {
    if ($deck) { try { $deck.Close() } catch {} }
    if ($ppt) { try { $ppt.Quit() } catch {} }
    foreach ($obj in @($slide, $deck, $ppt)) {
        if ($obj) { try { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($obj) } catch {} }
    }
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}

Write-Output ('PPTX=' + $posterPptx)
Write-Output ('PREVIEW=' + $previewPng)
Write-Output ('AUDIT=' + $auditJson)
