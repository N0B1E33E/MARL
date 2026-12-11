param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$inputPptx = Join-Path $ProjectRoot 'output\poster\Eric_Chen_CS5180_MARL_Poster_Typography_Consistency_Revision.pptx'
$outputDir = Join-Path $ProjectRoot 'output\pdf'
$outputPdf = Join-Path $outputDir 'Eric_Chen_CS5180_MARL_Poster_A0_full_size.pdf'

if (-not (Test-Path -LiteralPath $inputPptx)) {
    throw ('Final poster not found: ' + $inputPptx)
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
if (Test-Path -LiteralPath $outputPdf) {
    Remove-Item -LiteralPath $outputPdf -Force
}

$powerPoint = $null
$deck = $null
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $powerPoint.DisplayAlerts = 1
    $deck = $powerPoint.Presentations.Open($inputPptx, $true, $false, $false)

    if ($deck.Slides.Count -ne 1) {
        throw ('Expected one poster slide, found ' + $deck.Slides.Count)
    }

    $expectedWidth = 1188.0 / 25.4 * 72.0
    $expectedHeight = 840.0 / 25.4 * 72.0
    $actualWidth = [double]$deck.PageSetup.SlideWidth
    $actualHeight = [double]$deck.PageSetup.SlideHeight
    if ([Math]::Abs($actualWidth - $expectedWidth) -gt 0.2 -or [Math]::Abs($actualHeight - $expectedHeight) -gt 0.2) {
        throw ('Unexpected poster size in points: ' + $actualWidth + ' x ' + $actualHeight)
    }

    # 32 is ppSaveAsPDF. The source PPTX is opened read-only and remains unchanged.
    $deck.SaveAs($outputPdf, 32)
}
finally {
    if ($null -ne $deck) {
        $deck.Close()
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($deck)
    }
    if ($null -ne $powerPoint) {
        $powerPoint.Quit()
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}

if (-not (Test-Path -LiteralPath $outputPdf)) {
    throw ('PDF export failed: ' + $outputPdf)
}

Write-Output ('PDF=' + $outputPdf)
