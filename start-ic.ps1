Set-Location 'C:\Users\Marci\Desktop\nexus-trade'
$env:NEXUS_STOP_FLAG = 'C:\Users\Marci\Desktop\nexus-trade\ic.stop'
$PID | Out-File 'C:\Users\Marci\Desktop\nexus-trade\ic.pid'
uv run nexus-trade --env .env.ictrading
