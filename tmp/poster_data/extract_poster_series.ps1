$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$posterAssets = Join-Path $projectRoot 'poster_assets'

function Get-PathPairs([string]$pathData) {
    $numbers = [regex]::Matches($pathData, '-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?') |
        ForEach-Object { [double]::Parse($_.Value, [Globalization.CultureInfo]::InvariantCulture) }
    if (($numbers.Count % 2) -ne 0) { throw "Odd coordinate count in SVG path." }
    $pairs = for ($i = 0; $i -lt $numbers.Count; $i += 2) {
        [pscustomobject]@{ x = $numbers[$i]; y = $numbers[$i + 1] }
    }
    return @($pairs)
}

function Get-FillPathPairs([string]$pathData) {
    $parts = $pathData -split '[VLZ]'
    $first = @(Get-PathPairs $parts[0])
    $verticalY = [double]::Parse($parts[1], [Globalization.CultureInfo]::InvariantCulture)
    $second = @(Get-PathPairs $parts[2])
    return @($first + [pscustomobject]@{ x = $first[-1].x; y = $verticalY } + $second)
}

function Export-QfixPaperSeries(
    [string]$svgPath,
    [string]$outputPath,
    [double]$x0,
    [double]$x1,
    [double]$y0,
    [double]$y1,
    [double]$value0,
    [double]$value1
) {
    [xml]$svg = Get-Content $svgPath -Raw
    # The fourth blue path is the second-row, first-column panel: 5v5 | Terran.
    $meanPath = $svg.SelectNodes("//*[local-name()='path' and @stroke='#4878d0']")[3]
    $bandPath = $svg.SelectNodes("//*[local-name()='path' and @fill='#4878d0']")[3]
    $mean = @(Get-PathPairs $meanPath.d)
    $band = @(Get-FillPathPairs $bandPath.d)
    if ($mean.Count -ne 100 -or $band.Count -ne 200) {
        throw "Unexpected QFIX SVG point count: mean=$($mean.Count), band=$($band.Count)."
    }

    $rows = for ($i = 0; $i -lt $mean.Count; $i++) {
        $lowerSvg = $band[$i]
        $upperSvg = $band[$band.Count - 1 - $i]
        $scaleY = ($value1 - $value0) / ($y1 - $y0)
        [pscustomobject]@{
            # The SVG contains exactly 100 evenly spaced checkpoints from 0.1M to 10.0M.
            environment_steps = ($i + 1) * 100000
            paper_mean = $value0 + ($mean[$i].y - $y0) * $scaleY
            paper_ci_low = $value0 + ($lowerSvg.y - $y0) * $scaleY
            paper_ci_high = $value0 + ($upperSvg.y - $y0) * $scaleY
        }
    }
    $rows | Export-Csv $outputPath -NoTypeInformation
}

Export-QfixPaperSeries `
    -svgPath "$posterAssets\qfix-winrate.svg" `
    -outputPath "$PSScriptRoot\qfix_paper_5v5_terran_winrate.csv" `
    -x0 48.609376 -x1 247.82552 `
    -y0 132.06041 -y1 201.78958 `
    -value0 0.20 -value1 0.80

Export-QfixPaperSeries `
    -svgPath "$posterAssets\qfix-return.svg" `
    -outputPath "$PSScriptRoot\qfix_paper_5v5_terran_return.csv" `
    -x0 40.296876 -x1 242.28386 `
    -y0 133.82604 -y1 200.02396 `
    -value0 10.0 -value1 20.0

$runs = [ordered]@{
    mappo_v1 = "$projectRoot\checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1\metrics.jsonl"
    mappo_v2_popart = "$projectRoot\checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1_popart\metrics.jsonl"
    mappo_v3_fixed = "$projectRoot\checkpoints\mappo_new\smacv2_terran_5v5_d7_dense_terminal_transitions3200_adamrescale0_seed1\metrics.jsonl"
}

foreach ($entry in $runs.GetEnumerator()) {
    $records = @(Get-Content $entry.Value | ForEach-Object { $_ | ConvertFrom-Json })
    $previousUpdate = $null
    $segmentId = 1
    $rows = foreach ($record in $records) {
        if ($null -ne $previousUpdate -and ($record.update - $previousUpdate) -gt 10) {
            $segmentId += 1
        }
        $previousUpdate = $record.update
        [pscustomobject]@{
            segment_id = $segmentId
            update = $record.update
            environment_steps = $record.environment_steps
            episodes = $record.episodes
            elapsed_seconds = $record.elapsed_seconds
            recent_win_rate = $record.recent_win_rate
            recent_mean_return = $record.recent_mean_return
            best_update = $record.best_update
            best_training_win_rate = $record.best_training_win_rate
            best_training_return = $record.best_training_return
            actor_loss = $record.actor_loss
            critic_loss = $record.critic_loss
            entropy = $record.entropy
            approx_kl = $record.approx_kl
            explained_variance = $record.explained_variance
            protocol_restarts = $record.protocol_restarts
            timestamp_utc = $record.timestamp_utc
        }
    }
    $rows | Export-Csv "$PSScriptRoot\$($entry.Key).csv" -NoTypeInformation
}

$evaluationFiles = @(
    "$projectRoot\evaluation_results\poster\qfix_update21830_steps8796203_seed10001_episodes500.json",
    "$projectRoot\evaluation_results\poster\mappo_update500_steps1613489_seed10001_episodes500.json"
)
$evaluationRows = foreach ($path in $evaluationFiles) {
    $record = Get-Content $path -Raw | ConvertFrom-Json
    $metrics = $record.metrics.checkpoint
    [pscustomobject]@{
        algorithm = $record.algorithm
        checkpoint_update = $record.checkpoint_progress.completed_update
        checkpoint_environment_steps = $record.checkpoint_progress.environment_steps
        evaluation_seed = $record.evaluation_seed
        evaluation_episodes = $metrics.episodes
        wins = $metrics.wins
        greedy_win_rate = $metrics.win_rate
        win_rate_ci_low = $metrics.win_rate_ci_low
        win_rate_ci_high = $metrics.win_rate_ci_high
        mean_return = $metrics.mean_return
        mean_return_ci_low = $metrics.mean_return_ci_low
        mean_return_ci_high = $metrics.mean_return_ci_high
        evaluation_protocol_restarts = $metrics.protocol_restarts
        source_path = $path
    }
}
$evaluationRows | Export-Csv "$PSScriptRoot\final_greedy_evaluation.csv" -NoTypeInformation

