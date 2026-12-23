param([Parameter(Mandatory=$true)][string] $OutputDirectory)
$ErrorActionPreference = "Stop"
Add-Type -Path (Join-Path $PSScriptRoot "permute.cs") -CompilerOptions "/optimize"
[VideoPermutations]::Run($OutputDirectory, 65536)
