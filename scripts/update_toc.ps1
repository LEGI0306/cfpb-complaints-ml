# Updates the table of contents and page fields of the report in Microsoft Word, then exports a PDF copy.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File scripts\update_toc.ps1
$docx = (Resolve-Path "report\MLDA.CW1.18223_Report.docx").Path
$pdf  = [System.IO.Path]::ChangeExtension($docx, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($docx)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    foreach ($s in $doc.Sections) { foreach ($h in $s.Footers) { $h.Range.Fields.Update() | Out-Null } }
    $doc.Save()
    try { $doc.ExportAsFixedFormat($pdf, 17); "PDF: $pdf" } catch { "PDF export not available: $($_.Exception.Message)" }
    "Pages: " + $doc.ComputeStatistics(2)
    "Words: " + $doc.ComputeStatistics(0)
    $doc.Close()
} finally { $word.Quit() }
