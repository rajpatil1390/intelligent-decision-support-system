<#
.SYNOPSIS
  Start, stop or open the IDSS server on AWS EC2.
.DESCRIPTION
  Finds the server by its tag Name=idss, so no ID is stored here. To choose one yourself, add -InstanceId <INSTANCE_ID>.
  The server costs about $0.11 per hour while it runs. Closing the tunnel does NOT stop it.
.EXAMPLE
  .\deploy\aws\ec2\idss.ps1 start
  .\deploy\aws\ec2\idss.ps1 tunnel
  .\deploy\aws\ec2\idss.ps1 stop
#>
param(
    [Parameter(Mandatory)][ValidateSet("status", "start", "tunnel", "stop")][string]$Action,
    [string]$InstanceId,
    [string]$AwsProfile = "idss",
    [string]$Region = "ap-south-1",
    [int]$LocalPort = 8601
)
$ErrorActionPreference = "Stop"
$common = @("--profile", $AwsProfile, "--region", $Region)

function Assert-Aws([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed. If the login ended, run: aws login --profile $AwsProfile" }
}

if (-not $InstanceId) {
    $found = aws ec2 describe-instances @common --filters "Name=tag:Name,Values=idss" "Name=instance-state-name,Values=pending,running,stopping,stopped" --query "Reservations[].Instances[].InstanceId" --output text
    Assert-Aws "Finding the server"
    $ids = @("$found" -split "\s+" | Where-Object { $_ })
    if ($ids.Count -ne 1) { throw "Expected one server with the tag Name=idss, found $($ids.Count). Use -InstanceId." }
    $InstanceId = $ids[0]
}

switch ($Action) {
    "status" {
        aws ec2 describe-instances @common --instance-ids $InstanceId --query "Reservations[0].Instances[0].State.Name" --output text
        Assert-Aws "Reading the state"
    }
    "start" {
        aws ec2 start-instances @common --instance-ids $InstanceId --query "StartingInstances[0].CurrentState.Name" --output text
        Assert-Aws "Starting the server"
        Write-Host "Waiting for Session Manager (usually under a minute)..."
        $ping = ""
        for ($try = 0; $try -lt 40 -and $ping -ne "Online"; $try++) {
            if ($try) { Start-Sleep -Seconds 5 }
            $ping = aws ssm describe-instance-information @common --filters "Key=InstanceIds,Values=$InstanceId" --query "InstanceInformationList[0].PingStatus" --output text
            Assert-Aws "Checking Session Manager"
        }
        if ($ping -ne "Online") { throw "The server was started and costs money, but Session Manager is not ready. Try 'tunnel' later, or 'stop'." }
        Write-Host "Ready. Next: idss.ps1 tunnel. The server switches itself off 4 hours after this start."
    }
    "tunnel" {
        Write-Host "Open http://localhost:$LocalPort and keep this window open. Ctrl+C closes the tunnel, not the server."
        aws ssm start-session @common --target $InstanceId --document-name AWS-StartPortForwardingSession --parameters "portNumber=8501,localPortNumber=$LocalPort"
        Assert-Aws "Opening the tunnel"
    }
    "stop" {
        aws ec2 stop-instances @common --instance-ids $InstanceId --query "StoppingInstances[0].CurrentState.Name" --output text
        Assert-Aws "Stopping the server"
        aws ec2 wait instance-stopped @common --instance-ids $InstanceId
        Assert-Aws "Waiting for the stop"
        Write-Host "Stopped. Only the disk still costs money."
    }
}
