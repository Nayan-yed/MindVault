<#
.SYNOPSIS
    Interactive smoke-test script for MindVault grounded Q&A (POST /api/v1/conversations/{id}/messages).

.DESCRIPTION
    Prompts for email and password (SecureString; never stored or logged), logs in with
    the required Origin header, checks GET /api/v1/users/me for llm_cloud_consent (never
    enabling it silently: if not already true, explains that document excerpts are sent to
    Google's free tier and requires typing 'yes' before enabling; never alters an existing
    true setting), creates a conversation, sends each question argument, and prints the
    verdict, status, answer, and citation document titles/pages locally.

.EXAMPLE
    .\backend\scripts\rag_smoke.ps1 "What are the main topics in module 3?"
    .\backend\scripts\rag_smoke.ps1 -Mode agent "What are the main topics in module 3?"
#>

[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:3000",
    [string]$Origin = "http://localhost:3000",
    [ValidateSet("rag", "agent")]
    [string]$Mode = "rag",
    [Parameter(Mandatory = $true, Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Questions
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Invoke-Utf8JsonRequest {
    param(
        [ValidateSet("Post", "Patch", "Get")]
        [string]$Method,
        [string]$Uri,
        [hashtable]$Headers,
        [string]$Body,
        [Microsoft.PowerShell.Commands.WebRequestSession]$WebSession,
        [switch]$CreateSession
    )
    $params = @{
        Method          = $Method
        Uri             = $Uri
        Headers         = $Headers
        UseBasicParsing = $true
    }
    if ($null -ne $Body -and $Body.Length -gt 0) {
        $params["ContentType"] = "application/json; charset=utf-8"
        $params["Body"] = [System.Text.Encoding]::UTF8.GetBytes($Body)
    }

    if ($CreateSession) {
        $resp = Invoke-WebRequest @params -SessionVariable newSession
        $jsonText = [System.Text.Encoding]::UTF8.GetString($resp.RawContentStream.ToArray())
        return [PSCustomObject]@{
            Data    = ($jsonText | ConvertFrom-Json)
            Session = $newSession
        }
    }
    else {
        $resp = Invoke-WebRequest @params -WebSession $WebSession
        $jsonText = [System.Text.Encoding]::UTF8.GetString($resp.RawContentStream.ToArray())
        return ($jsonText | ConvertFrom-Json)
    }
}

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

$base = $BaseUrl.TrimEnd("/")
$headers = @{
    "Origin" = $Origin
}

$loginResult = Invoke-Utf8JsonRequest `
    -Method "Post" `
    -Uri "$base/api/v1/auth/login" `
    -Headers $headers `
    -Body $loginBody `
    -CreateSession
$loginBody = $null
$loginResp = $loginResult.Data
$session = $loginResult.Session

Write-Host "Authenticated as $($loginResp.email)." -ForegroundColor Green

$me = Invoke-Utf8JsonRequest `
    -Method "Get" `
    -Uri "$base/api/v1/users/me" `
    -Headers $headers `
    -WebSession $session

$hasConsent = $false
$settingsProp = $me.PSObject.Properties["settings"]
if ($null -ne $settingsProp -and $null -ne $settingsProp.Value) {
    $consentProp = $settingsProp.Value.PSObject.Properties["llm_cloud_consent"]
    if ($null -ne $consentProp) {
        $hasConsent = ($consentProp.Value -eq $true)
    }
}

if ($hasConsent) {
    Write-Host "Cloud LLM consent is already enabled on this account (unchanged)." -ForegroundColor DarkGray
}
else {
    Write-Host ""
    Write-Host "NOTICE: Answering questions sends retrieved excerpts of your documents to Google's free-tier Gemini API." -ForegroundColor Yellow
    Write-Host "Cloud LLM consent (llm_cloud_consent) is currently not enabled on your account." -ForegroundColor Yellow
    $confirm = Read-Host "Type 'yes' to enable llm_cloud_consent and continue (anything else cancels)"
    if ($confirm -cne "yes") {
        Write-Host "Cancelled. Your account settings were not modified." -ForegroundColor Red
        exit 1
    }

    $consentBody = @{ llm_cloud_consent = $true } | ConvertTo-Json -Compress
    $null = Invoke-Utf8JsonRequest `
        -Method "Patch" `
        -Uri "$base/api/v1/users/me" `
        -Headers $headers `
        -Body $consentBody `
        -WebSession $session
    Write-Host "Cloud LLM consent enabled (llm_cloud_consent=true)." -ForegroundColor Green
}

$conv = Invoke-Utf8JsonRequest `
    -Method "Post" `
    -Uri "$base/api/v1/conversations" `
    -Headers $headers `
    -Body "{}" `
    -WebSession $session

Write-Host "Created conversation $($conv.id)." -ForegroundColor DarkGray

foreach ($q in $Questions) {
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Question ($Mode): $q" -ForegroundColor Cyan

    $msgBody = @{ content = $q; mode = $Mode } | ConvertTo-Json -Compress
    try {
        $exchange = Invoke-Utf8JsonRequest `
            -Method "Post" `
            -Uri "$base/api/v1/conversations/$($conv.id)/messages" `
            -Headers $headers `
            -Body $msgBody `
            -WebSession $session
    }
    catch {
        $httpStatus = $null
        $rawErrBody = $null

        $respProp = $_.Exception.PSObject.Properties["Response"]
        if ($null -ne $respProp -and $null -ne $respProp.Value) {
            $statusProp = $respProp.Value.PSObject.Properties["StatusCode"]
            if ($null -ne $statusProp -and $null -ne $statusProp.Value) {
                $httpStatus = [int]$statusProp.Value
            }
            $errStream = $respProp.Value.GetResponseStream()
            if ($null -ne $errStream) {
                if ($errStream.CanSeek) {
                    $errStream.Position = 0
                }
                $reader = New-Object System.IO.StreamReader($errStream, [System.Text.Encoding]::UTF8)
                $rawErrBody = $reader.ReadToEnd()
            }
        }
        if ([string]::IsNullOrWhiteSpace($rawErrBody)) {
            $edProp = $_.PSObject.Properties["ErrorDetails"]
            if ($null -ne $edProp -and $null -ne $edProp.Value) {
                $msgProp = $edProp.Value.PSObject.Properties["Message"]
                if ($null -ne $msgProp) {
                    $rawErrBody = [string]$msgProp.Value
                }
            }
        }

        $statusLabel = if ($null -ne $httpStatus) { "HTTP $httpStatus" } else { "Request failed" }
        $parsedErr = $null
        if (-not [string]::IsNullOrWhiteSpace($rawErrBody)) {
            try {
                $parsedErr = $rawErrBody | ConvertFrom-Json
            }
            catch {
                $parsedErr = $null
            }
        }

        $errObjProp = if ($null -ne $parsedErr) { $parsedErr.PSObject.Properties["error"] } else { $null }
        if ($null -ne $errObjProp -and $null -ne $errObjProp.Value) {
            $codeProp = $errObjProp.Value.PSObject.Properties["code"]
            $msgProp = $errObjProp.Value.PSObject.Properties["message"]
            $errCode = if ($null -ne $codeProp) { [string]$codeProp.Value } else { "unknown" }
            $errMsg = if ($null -ne $msgProp) { [string]$msgProp.Value } else { $rawErrBody }
            Write-Host ("  ERROR ({0}) [{1}]: {2}" -f $statusLabel, $errCode, $errMsg) -ForegroundColor Red
        }
        elseif (-not [string]::IsNullOrWhiteSpace($rawErrBody)) {
            Write-Host ("  ERROR ({0}): {1}" -f $statusLabel, $rawErrBody) -ForegroundColor Red
        }
        else {
            Write-Host ("  ERROR ({0}): {1}" -f $statusLabel, $_.Exception.Message) -ForegroundColor Red
        }
        continue
    }

    $asst = $exchange.assistant_message
    $verdict = if ($asst.verdict) { $asst.verdict } else { "none" }
    Write-Host ("  Status: {0} | Verdict: {1} | Model: {2}" -f $asst.status, $verdict, $asst.model_id) -ForegroundColor Yellow
    if ($null -ne $asst.latency_ms) {
        Write-Host ("  Tokens: prompt={0}, completion={1}, thinking={2} | Latency: {3} ms" -f `
                $asst.prompt_tokens, $asst.completion_tokens, $asst.thinking_tokens, $asst.latency_ms) -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host $asst.content

    $citations = @(if ($null -ne $asst.citations) { $asst.citations })
    if ($citations.Count -gt 0) {
        Write-Host ""
        Write-Host "  Citations:" -ForegroundColor Green
        foreach ($cit in $citations) {
            $pages = if ($null -ne $cit.page_start) {
                if ($cit.page_end -and $cit.page_end -ne $cit.page_start) {
                    "p.$($cit.page_start)-$($cit.page_end)"
                }
                else {
                    "p.$($cit.page_start)"
                }
            }
            else {
                "p.-"
            }
            Write-Host ("    [{0}] {1} ({2}) [{3}]" -f $cit.marker, $cit.document_title_snapshot, $pages, $cit.source_status) -ForegroundColor Gray
        }
    }
    else {
        Write-Host ""
        Write-Host "  Citations: (none)" -ForegroundColor DarkGray
    }
}
