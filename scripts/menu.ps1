# 启动.bat 的菜单：画出选项、读一个按键，用退出码把选择（0~6）交回给 bat。
# 文件必须是带 BOM 的 UTF-8，Windows PowerShell 5.1 才能正确读出中文。
$items = @(
    @('1', '启动预览',       '普通权限：预览 / 识别 / 硬件按键挂机'),
    @('2', '管理员启动',     '软件注入按键、寻路调试需要（会弹 UAC）'),
    @('3', '外网访问',       '带口令启动 + 内网穿透'),
    @('4', '自动寻路爬到顶', '真机、管理员、已标定参数'),
    @('5', '寻路单帧校准',   '只定位不发键，检查定位是否对得上'),
    @('6', '打包 exe',       ''),
    @('0', '退出',           '')
)

function Pad([string]$s, [int]$width) {
    # 中文在等宽终端里占两格，按显示宽度补空格才能对齐
    $w = 0
    foreach ($c in $s.ToCharArray()) { if ([int]$c -gt 255) { $w += 2 } else { $w += 1 } }
    return $s + (' ' * [Math]::Max(1, $width - $w))
}

Write-Host ''
Write-Host '  ================  MapleStoryFarm  ================' -ForegroundColor Cyan
Write-Host ''
foreach ($it in $items) {
    Write-Host ('    ' + $it[0] + '. ') -NoNewline -ForegroundColor Yellow
    Write-Host (Pad $it[1] 18) -NoNewline
    Write-Host $it[2] -ForegroundColor DarkGray
}
Write-Host ''
Write-Host '  ==================================================' -ForegroundColor Cyan
Write-Host ''
Write-Host '  请按数字键选择: ' -NoNewline

while ($true) {
    try {
        $ch = [string][Console]::ReadKey($true).KeyChar
    } catch {
        # 标准输入被重定向（没有真正的控制台）：改读一行
        $line = [Console]::In.ReadLine()
        if ($null -eq $line) { exit 0 }
        $ch = $line.Trim()
    }
    if ($ch -match '^[0-6]$') {
        Write-Host $ch
        exit [int]$ch
    }
}
