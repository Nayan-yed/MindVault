<#
.SYNOPSIS
    Interactive smoke-test script for MindVault POST /api/v1/search (vector + keyword modes).

.DESCRIPTION
    Prompts for email and password (SecureString; never stored or logged), logs in with
    the required Origin header, runs vector and keyword searches for each query argument,
    and prints rank, document title, page range, score, and a 120-character snippet.

.EXAMPLE
    .\backend\scripts\search_smoke.ps1 "attention mechanism" "transformer scaling"
#>

[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:3000",
    [string]$Origin = "http://localhost:3000",
    [int]$TopK = 5,
    [Parameter(Mandatory = $true, Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Queries
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$email = Read-Host "Email"
$securePass = Read-Host "Password" -AsSecureString

$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($securePass)
try {
    $plainPass = [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    $loginBody = @{ email = $email; password = $plainPass } | ConvertTo-Json -Compress
}
finally {
    [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    $plainPass = $null
}

$headers = @{
    "Origin"       = $Origin
    "Content-Type" = "application/json"
}

$session = $null
$loginResp = Invoke-RestMethod `
    -Method Post `
    -Uri "$($BaseUrl.TrimEnd('/'))/api/v1/auth/login" `
    -Headers $headers `
    -Body $loginBody `
    -SessionVariable session
$loginBody = $null

Write-Host "Authenticated as $($loginResp.email)." -ForegroundColor Green

foreach ($q in $Queries) {
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Query: $q" -ForegroundColor Cyan

    foreach ($mode in @("vector", "keyword")) {
        Write-Host ""
        Write-Host "  Mode: $mode (top_k=$TopK)" -ForegroundColor Yellow

        $searchBody = @{
            query = $q
            mode  = $mode
            top_k = $TopK
        } | ConvertTo-Json -Compress

        $resp = Invoke-RestMethod `
            -Method Post `
            -Uri "$($BaseUrl.TrimEnd('/'))/api/v1/search" `
            -Headers $headers `
            -Body $searchBody `
            -WebSession $session

        if (-not $resp.items -or $resp.items.Count -eq 0) {
            Write-Host "    (no results)" -ForegroundColor DarkGray
            continue
        }

        $rank = 0
        foreach ($item in $resp.items) {
            $rank++
            $pages = if ($null -ne $item.page_start) {
                if ($item.page_end -and $item.page_end -ne $item.page_start) {
                    "p.$($item.page_start)-$($item.page_end)"
                }
                else {
                    "p.$($item.page_start)"
                }
            }
            else {
                "p.-"
            }

            $rawSnippet = ($item.snippet -replace "\s+", " ").Trim()
            $shortSnippet = if ($rawSnippet.Length -gt 120) {
                $rawSnippet.Substring(0, 117) + "..."
            }
            else {
                $rawSnippet
            }

            $scoreFmt = [string]::Format("{0:F4}", [double]$item.score)
            Write-Host ("    #{0} [{1}] {2} ({3})" -f $rank, $scoreFmt, $item.document_title, $pages)
            Write-Host ("       {0}" -f $shortSnippet) -ForegroundColor Gray
        }
    }
}
