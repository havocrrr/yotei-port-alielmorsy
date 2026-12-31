param(
    [Parameter(Mandatory = $true)]
    [string]$SessionDir
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $SessionDir)) {
    Write-Error "Session directory not found: $SessionDir"
    exit 1
}

$SessionDir = (Resolve-Path $SessionDir).Path
$sb = New-Object System.Text.StringBuilder

function Add-Line([string]$text = "") {
    [void]$sb.AppendLine($text)
}

function Get-Percentile([double[]]$sorted, [double]$p) {
    if ($sorted.Count -eq 0) { return 0.0 }
    $idx = [int][math]::Floor($p * ($sorted.Count - 1))
    $idx = [math]::Max(0, [math]::Min($sorted.Count - 1, $idx))
    return $sorted[$idx]
}

Add-Line "# Kyty Diagnostic Session Report"
Add-Line ""
Add-Line "- **Session:** ``$SessionDir``"
Add-Line "- **Generated:** $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Add-Line ""

# 1. frames.csv analysis
$framesCsv = Join-Path $SessionDir "frames.csv"
if (Test-Path $framesCsv) {
    $allRows = @(Import-Csv $framesCsv)
    $playRows = @($allRows | Where-Object { [double]$_.at_s -ge 15.0 })
    $steadyRows = @($playRows | Where-Object { [double]$_.frame_ms -lt 250.0 })

    Add-Line "## 1. Frame-Time Summary (``frames.csv``)"
    Add-Line ""
    if ($playRows.Count -eq 0) {
        Add-Line "_No frames recorded at ``at_s >= 15.0s`` (total rows: $($allRows.Count))._"
    } else {
        $allMs = [double[]]@($playRows | ForEach-Object { [double]$_.frame_ms } | Sort-Object)
        $allAvg = ($allMs | Measure-Object -Average).Average
        $allLow1 = 1000.0 / (Get-Percentile $allMs 0.99)
        $allLow01 = 1000.0 / (Get-Percentile $allMs 0.999)

        $stMs = [double[]]@($steadyRows | ForEach-Object { [double]$_.frame_ms } | Sort-Object)
        $stAvg = if ($stMs.Count -gt 0) { ($stMs | Measure-Object -Average).Average } else { 0.0 }
        $stVar = 0.0
        if ($stMs.Count -gt 1) {
            $sumSq = 0.0
            foreach ($v in $stMs) { $d = $v - $stAvg; $sumSq += $d * $d }
            $stVar = $sumSq / ($stMs.Count - 1)
        }
        $stP95 = Get-Percentile $stMs 0.95
        $stP99 = Get-Percentile $stMs 0.99
        $stLow1 = if ($stP99 -gt 0) { 1000.0 / $stP99 } else { 0.0 }
        $stLow01 = if ($stMs.Count -gt 0) { 1000.0 / (Get-Percentile $stMs 0.999) } else { 0.0 }

        Add-Line "| Window | Frames | Avg FPS | 1% Low FPS | 0.1% Low FPS | Avg (ms) | p95 (ms) | p99 (ms) | Variance (ms^2) |"
        Add-Line "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        Add-Line ('| All (`at_s >= 15s`) | {0} | {1:F2} | {2:F2} | {3:F2} | {4:F2} | {5:F2} | {6:F2} | - |' -f `
            $allMs.Count, (1000.0 / $allAvg), $allLow1, $allLow01, $allAvg, (Get-Percentile $allMs 0.95), (Get-Percentile $allMs 0.99))
        if ($stMs.Count -gt 0) {
            Add-Line ('| Steady (`frame_ms < 250`) | {0} | {1:F2} | {2:F2} | {3:F2} | {4:F2} | {5:F2} | {6:F2} | {7:F2} |' -f `
                $stMs.Count, (1000.0 / $stAvg), $stLow1, $stLow01, $stAvg, $stP95, $stP99, $stVar)
        }
        Add-Line ""

        # Subsystem averages over steady frames
        $cols = @(
            "gpu_ran_ms", "gpu_nolist_ms", "gpu_labels_ms", "gpu_card_ms",
            "gpu_readback_ms", "gpu_drawthreads_ms", "gpu_recorder_ms",
            "gpu_compile_ms", "present_ms", "game_wait_gpu_ms", "game_readback_ms"
        )
        Add-Line "### Subsystem Averages (Steady-State)"
        Add-Line ""
        Add-Line "| Metric | Avg (ms/frame) |"
        Add-Line "|---|---:|"
        $target = if ($steadyRows.Count -gt 0) { $steadyRows } else { $playRows }
        foreach ($c in $cols) {
            if ($target[0].PSObject.Properties[$c]) {
                $avg = ($target | ForEach-Object { [double]$_.$c } | Measure-Object -Average).Average
                Add-Line ("| ``{0}`` | {1:F3} |" -f $c, $avg)
            }
        }
        Add-Line ""

        $avgDraws = ($target | ForEach-Object { [double]$_.draws } | Measure-Object -Average).Average
        $avgDisp  = ($target | ForEach-Object { [double]$_.dispatches } | Measure-Object -Average).Average
        $avgSub   = ($target | ForEach-Object { [double]$_.submits } | Measure-Object -Average).Average
        $totShd   = ($playRows | ForEach-Object { [double]$_.shaders_compiled } | Measure-Object -Sum).Sum
        $totPipe  = ($playRows | ForEach-Object { [double]$_.pipelines_created } | Measure-Object -Sum).Sum
        Add-Line ('- **Workload:** avg `{0:F1}` draws/f, `{1:F1}` dispatches/f, `{2:F1}` submits/f | **Compiles:** `{3}` shaders, `{4}` pipelines' -f `
            $avgDraws, $avgDisp, $avgSub, $totShd, $totPipe)
        Add-Line ""

        # Top 10 worst hitch frames
        Add-Line '### Top 10 Worst Hitch Frames (`at_s >= 15s`)'
        Add-Line ""
        Add-Line '| Rank | Time (`at_s`) | Frame (`ms`) | Dominant Column | Dominant (`ms`) | Shaders | Pipelines |'
        Add-Line "|---:|---:|---:|---|---:|---:|---:|"
        $worst = @($playRows | Sort-Object { [double]$_.frame_ms } -Descending | Select-Object -First 10)
        $rank = 1
        foreach ($r in $worst) {
            $domName = "-"
            $domVal = 0.0
            foreach ($c in $cols) {
                if ($r.PSObject.Properties[$c]) {
                    $v = [double]$r.$c
                    if ($v -gt $domVal) { $domVal = $v; $domName = $c }
                }
            }
            Add-Line ("| {0} | {1:F2}s | {2:F2} | ``{3}`` | {4:F2} | {5} | {6} |" -f `
                $rank, [double]$r.at_s, [double]$r.frame_ms, $domName, $domVal, $r.shaders_compiled, $r.pipelines_created)
            $rank++
        }
        Add-Line ""
    }
} else {
    Add-Line "## 1. Frame-Time Summary"
    Add-Line ""
    Add-Line "_``frames.csv`` not found in session directory._"
    Add-Line ""
}

# 2. GPU telemetry
$gpuCsv = Join-Path $SessionDir "gpu_telemetry.csv"
if (Test-Path $gpuCsv) {
    $gRows = @(Import-Csv $gpuCsv)
    if ($gRows.Count -gt 0) {
        function Get-GpuStat($colName) {
            $vals = @($gRows | ForEach-Object {
                $raw = $_.$colName
                if ($null -ne $raw -and $raw -match '(-?\d+(\.\d+)?)') { [double]$matches[1] }
            })
            if ($vals.Count -eq 0) { return @{ Avg = 0.0; Max = 0.0 } }
            return @{
                Avg = ($vals | Measure-Object -Average).Average
                Max = ($vals | Measure-Object -Maximum).Maximum
            }
        }
        $util = Get-GpuStat "utilization.gpu [%]"
        $vram = Get-GpuStat "memory.used [MiB]"
        $pwr  = Get-GpuStat "power.draw [W]"
        $tmp  = Get-GpuStat "temperature.gpu"
        $clk  = Get-GpuStat "clocks.current.graphics [MHz]"

        Add-Line "## 2. GPU Telemetry (``nvidia-smi``)"
        Add-Line ""
        Add-Line "| Metric | Average | Peak |"
        Add-Line "|---|---:|---:|"
        Add-Line ("| GPU Utilization | {0:F1}% | {1:F1}% |" -f $util.Avg, $util.Max)
        Add-Line ("| VRAM Used | {0:F0} MiB | {1:F0} MiB |" -f $vram.Avg, $vram.Max)
        Add-Line ("| Power Draw | {0:F1} W | {1:F1} W |" -f $pwr.Avg, $pwr.Max)
        Add-Line ("| Temperature | {0:F1} C | {1:F1} C |" -f $tmp.Avg, $tmp.Max)
        Add-Line ("| Core Clock | {0:F0} MHz | {1:F0} MHz |" -f $clk.Avg, $clk.Max)
        Add-Line ""
    }
}

# 3. stderr / stdout PERF_DIAG & error extraction
$logFiles = @(
    (Join-Path $SessionDir "stderr.txt"),
    (Join-Path $SessionDir "stdout.txt")
) | Where-Object { Test-Path $_ }

if ($logFiles.Count -gt 0) {
    Add-Line "## 3. Engine Diagnostics (``PERF_DIAG``)"
    Add-Line ""
    $allLines = @()
    foreach ($lf in $logFiles) {
        $allLines += Get-Content $lf -ErrorAction SilentlyContinue
    }

    $diagTags = @("GPU_TIME:", "CARD_GAPS", "ASYNC_COMPUTE", "CARD_BUSY", "RECORD_THREAD:", "DRAW_RUNS", "DISPATCH_RUNS")
    $diagLines = @()
    foreach ($tag in $diagTags) {
        $match = $allLines | Where-Object { $_ -like "*$tag*" } | Select-Object -Last 1
        if ($match) { $diagLines += $match }
    }
    if ($diagLines.Count -gt 0) {
        Add-Line '```text'
        foreach ($dl in $diagLines) { Add-Line $dl }
        Add-Line '```'
        Add-Line ""
    }

    $waitsIdx = -1
    for ($i = $allLines.Count - 1; $i -ge 0; $i--) {
        if ($allLines[$i] -match '^\s*WAITS:\s*$') { $waitsIdx = $i; break }
    }
    if ($waitsIdx -ge 0) {
        Add-Line "### Last ``WAITS`` Block"
        Add-Line ""
        Add-Line '```text'
        $endIdx = [math]::Min($allLines.Count - 1, $waitsIdx + 12)
        for ($i = $waitsIdx; $i -le $endIdx; $i++) {
            if ($allLines[$i] -match '^\s*$') { break }
            Add-Line $allLines[$i]
        }
        Add-Line '```'
        Add-Line ""
    }

    # Errors / crashes / anomalies
    $errMatches = @($allLines | Where-Object {
        $_ -match 'ErrorDeviceLost|VK_ERROR|\bEXIT\b|CheckFailed|\bassert\b|bad descriptor|\bwrong\s+[1-9]'
    } | Select-Object -Unique | Select-Object -First 40)

    Add-Line "## 4. Errors, Crashes & Warnings"
    Add-Line ""
    if ($errMatches.Count -eq 0) {
        Add-Line "_No matching errors, crashes, or ``wrong > 0`` warnings found._"
    } else {
        Add-Line '```text'
        foreach ($em in $errMatches) { Add-Line $em }
        Add-Line '```'
    }
    Add-Line ""
}

# 5. long_frames.txt
$longFrames = Join-Path $SessionDir "long_frames.txt"
if (Test-Path $longFrames) {
    Add-Line "## 5. Long Frames (``long_frames.txt``)"
    Add-Line ""
    Add-Line '```text'
    Get-Content $longFrames | ForEach-Object { Add-Line $_ }
    Add-Line '```'
    Add-Line ""
}

$reportPath = Join-Path $SessionDir "REPORT.md"
Set-Content -Path $reportPath -Value $sb.ToString() -Encoding UTF8
Write-Host "REPORT_WRITTEN: $reportPath"
