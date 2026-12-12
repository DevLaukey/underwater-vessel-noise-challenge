# Keeps Windows awake (display may still turn off) only while the given process is alive. Changes no power settings.
param([int]$JobPid)
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
while (Get-Process -Id $JobPid -ErrorAction SilentlyContinue) {
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    Start-Sleep -Seconds 30
}
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483648)       # release
