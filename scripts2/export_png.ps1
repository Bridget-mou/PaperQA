$out = "D:\MainData\学校相关\作业\创新工程\.ezness\png"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$src = "D:\MainData\学校相关\作业\创新工程\deliverables\第3份_P05_P06_检索与重排.pptx"
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($src, $true, $false, $false)
foreach ($i in 1..$pres.Slides.Count) {
  $pres.Slides.Item($i).Export((Join-Path $out ("slide$i.png")), "PNG", 1600, 900)
}
$pres.Close()
$pp.Quit()
Get-ChildItem $out | ForEach-Object { "$($_.Name)  $($_.Length)" }
