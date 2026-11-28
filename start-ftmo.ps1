Set-Location 'C:\Users\Marci\Desktop\nexus-trade'
$env:NEXUS_STOP_FLAG = 'C:\Users\Marci\Desktop\nexus-trade\ftmo.stop'
$PID | Out-File 'C:\Users\Marci\Desktop\nexus-trade\ftmo.pid'
uv run nexus-trade --env .env.ftmo
