# Cloud notes 02: EC2 plan

Goal: run the Docker setup from [note 01](01-docker.md) on one AWS server in Mumbai (`ap-south-1`), open it privately
from our laptops, and pay only for the hours we use.

**Status: steps A (budget alert), B (role and firewall), C (server) and D (IDSS running) were done on 1 January 2027,
so costs have started. Step E is almost done: only the automatic switch-off is still untested.** Prices were read from the AWS Price List on 1 January 2027, in USD, before tax.

```text
 your laptop                                 AWS, ap-south-1
┌───────────────────────┐                   ┌──────────────────────────────────┐
│ browser               │                   │ EC2 server, 8 GB, Ubuntu 24.04   │
│ http://localhost:8601 │                   │   ui  127.0.0.1:8501             │
│          │            │  encrypted tunnel │   api 127.0.0.1:8000             │
│          ▼            │ (Session Manager) │                                  │
│ AWS CLI + plugin ─────┼──────────────────▶│ disk 30 GB: code, images, runs   │
└───────────────────────┘                   │ firewall: nothing allowed in     │
                                            └──────────────────────────────────┘
```

## 1. What we will create

| Resource | Setting | Why |
|---|---|---|
| Budget | $15 a month, email alerts | Tells us early if something is left on |
| IAM role | `AmazonSSMManagedInstanceCore` only | Lets the server talk to Session Manager, nothing else |
| Security group (firewall) | No inbound rules | IDSS has no login, so nobody may reach it from the internet |
| EC2 server | `m7i-flex.large`: 2 vCPU, 8 GB | Largest memory the Free plan allows |
| Disk (EBS) | 30 GB gp3, encrypted | Keeps images and runs when the server is stopped |
| Public IP address | Automatic | The server needs a way out, to download packages. Nothing can come in |

Choices worth knowing:

- **Ubuntu, not Amazon Linux.** Ubuntu 24.04 has Docker Compose as a normal package. Amazon Linux 2023 does not.
- **No SSH key.** Session Manager replaces SSH, so there is no key to lose and no open port 22.
- **No NAT gateway and no load balancer.** Each would add a fixed monthly cost, and we do not need them for one server.
- **The server turns itself off 4 hours after each start.** A safety net for the day we forget.

## 2. Cost

| Part | Price | When we pay |
|---|---|---|
| Server | $0.10075 per hour | Only while it runs |
| Public IP address | $0.005 per hour | Only while the server runs |
| Disk, 30 GB | $0.0912 per GB-month = **$2.74 a month** | Always, until we delete it |
| Snapshot (backup) | $0.05 per GB-month | Only if we make one; at most $1.50 a month for the first |
| Budget alerts, IAM role, security group, Session Manager | Free | |

| Use | Hours a month | Cost a month |
|---|---|---|
| Stopped all month | 0 | $2.74 |
| **Our plan: about 3 hours on 20 days** | 60 | **$9.08** |
| 4 hours every day | 120 | $15.43 |
| Never stopped | 730 | $79.93 |

Running costs **about $0.11 an hour**. Forgetting the server for one full day costs about $2.54.

**Credits:** the balance was $120 on 1 January 2027, after we made the budget and the server. Six months of our plan uses
about $54.

**Deadline:** the Free plan ends on **1 July 2027**, or earlier if the credits run out. Copy any runs you want to keep
before that, or upgrade to the paid plan.

Not included: tax, LLM API charges, and data sent out of AWS above the free allowance ($0.1093 per GB).

## 3. Before we start

Every step that creates something needs a clear "yes" first. Commands are for PowerShell.

1. Install the Session Manager plugin, then open a **new** PowerShell window:

   ```powershell
   winget install Amazon.SessionManagerPlugin
   ```

2. Use our profile and Region in this window:

   ```powershell
   $env:AWS_PROFILE = "idss"; $env:AWS_REGION = "ap-south-1"
   ```

3. Check that we are signed in. If this fails, run `aws login --profile idss`.

   ```powershell
   aws sts get-caller-identity
   ```

4. Make a folder **outside the repository** for the small files below, and go there. Save the files as UTF-8 without
   BOM. `user-data.sh` must have Linux line endings (LF).

   ```powershell
   mkdir "$HOME\idss-aws"; cd "$HOME\idss-aws"
   ```

## 4. Step A: budget alert (free)

We do this first, so the alarm exists before the thing that costs money.

`budget.json`. Credits are excluded on purpose. Otherwise the credits would pay the bill, the budget would show $0, and
we would never get an alert.

```json
{
  "BudgetName": "idss-monthly",
  "BudgetType": "COST",
  "TimeUnit": "MONTHLY",
  "BudgetLimit": { "Amount": "15", "Unit": "USD" },
  "CostTypes": { "IncludeCredit": false, "IncludeRefund": false }
}
```

`alerts.json`. Replace the address in all three places. Do not commit this file.

```json
[
  {
    "Notification": { "NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN", "Threshold": 50, "ThresholdType": "PERCENTAGE" },
    "Subscribers": [{ "SubscriptionType": "EMAIL", "Address": "YOUR_EMAIL" }]
  },
  {
    "Notification": { "NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN", "Threshold": 80, "ThresholdType": "PERCENTAGE" },
    "Subscribers": [{ "SubscriptionType": "EMAIL", "Address": "YOUR_EMAIL" }]
  },
  {
    "Notification": { "NotificationType": "FORECASTED", "ComparisonOperator": "GREATER_THAN", "Threshold": 100, "ThresholdType": "PERCENTAGE" },
    "Subscribers": [{ "SubscriptionType": "EMAIL", "Address": "YOUR_EMAIL" }]
  }
]
```

```powershell
$acct = aws sts get-caller-identity --query Account --output text
```

```powershell
aws budgets create-budget --account-id $acct --budget file://budget.json --notifications-with-subscribers file://alerts.json
```

| Email arrives when | Meaning |
|---|---|
| We have used $7.50 | Normal late in the month. In the first week, check whether the server is on |
| We have used $12 | More than planned: stop the server and look |
| AWS predicts more than $15 | Needs some weeks of history before it is useful |

**An alert is only an email. It does not stop anything**, and it can be late: budget data is updated up to three times a
day. That is why we also have the 4-hour switch-off.

Check: `aws budgets describe-budgets --account-id $acct` shows `idss-monthly`.

## 5. Step B: role and firewall (free)

`trust.json` says who may use the role: only EC2 servers.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Principal": { "Service": "ec2.amazonaws.com" }, "Action": "sts:AssumeRole" }
  ]
}
```

Create the role, give it the Session Manager permission, and wrap it in an *instance profile*, the holder that attaches
a role to a server:

```powershell
aws iam create-role --role-name idss-ec2-role --assume-role-policy-document file://trust.json
```

```powershell
aws iam attach-role-policy --role-name idss-ec2-role --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
```

```powershell
aws iam create-instance-profile --instance-profile-name idss-ec2-profile
```

```powershell
aws iam add-role-to-instance-profile --instance-profile-name idss-ec2-profile --role-name idss-ec2-role
```

Create the firewall in the default network. A new security group allows nothing in and everything out, which is what we
want, so we add no rules:

```powershell
$vpc = aws ec2 describe-vpcs --filters Name=is-default,Values=true --query "Vpcs[0].VpcId" --output text
```

```powershell
$sg = aws ec2 create-security-group --group-name idss-sg --description "IDSS server, no inbound" --vpc-id $vpc --query GroupId --output text
```

## 6. Step C: start the server (costs begin here)

The files of this step are in [`deploy/aws/ec2/`](../../deploy/aws/ec2/README.md), with a helper to start, stop and open
the server.

`user-data.sh` runs once, as root, at the first start. It installs Docker, sets the 4-hour switch-off, and downloads our
code.

```bash
#!/bin/bash
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

# Safety net first: power off 4 hours after every boot. Power off means "stopped", so the disk is kept.
cat > /etc/systemd/system/idss-autostop.service <<'EOF'
[Unit]
Description=Stop this server to save money

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl poweroff
EOF

cat > /etc/systemd/system/idss-autostop.timer <<'EOF'
[Unit]
Description=Stop this server 4 hours after boot

[Timer]
OnBootSec=4h

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now idss-autostop.timer

apt-get update
apt-get install -y docker.io docker-compose-v2 docker-buildx git
git clone https://github.com/rajpatil1390/intelligent-decision-support-system.git /opt/idss
```

```powershell
$id = aws ec2 run-instances `
  --image-id resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id `
  --instance-type m7i-flex.large `
  --security-group-ids $sg `
  --iam-instance-profile Name=idss-ec2-profile `
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}" `
  --metadata-options "HttpTokens=required,HttpPutResponseHopLimit=1" `
  --instance-initiated-shutdown-behavior stop `
  --user-data file://user-data.sh `
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=idss}]" "ResourceType=volume,Tags=[{Key=Name,Value=idss}]" `
  --query "Instances[0].InstanceId" --output text
```

- `instance-initiated-shutdown-behavior stop`: when the timer powers the server off, AWS stops it and keeps the disk.
- `HttpTokens=required` and `HopLimit=1`: processes inside our containers cannot read the server's AWS credentials.
  This matters because IDSS can run code written by an LLM.

`Invalid IAM Instance Profile name` means the new profile is not ready yet. Wait a few seconds and run it again.

```powershell
aws ec2 wait instance-status-ok --instance-ids $id
```

## 7. Step D: run IDSS

Open a shell on the server:

```powershell
aws ssm start-session --target $id
```

On the server, wait for the setup script. It should say `status: done`:

```bash
cloud-init status --wait
```

Build and start, exactly as on the laptop. The first build downloads the ML packages, so it takes a few minutes.

```bash
cd /opt/idss
sudo docker compose -f deploy/docker/docker-compose.yml up --build -d
sudo docker compose -f deploy/docker/docker-compose.yml ps
```

Both services should become `healthy`. Without a `.env` file IDSS runs offline, and that is how we test first. To add an
LLM key later, create the file on the server with `sudo nano /opt/idss/.env`, then run `sudo chmod 600 /opt/idss/.env`
and the `up -d` command again. Never paste the key in a chat or commit it. A later step can move it to SSM Parameter
Store.

## 8. Step E: open it and test

In a second PowerShell window (set the profile, Region and `$id` again), open the tunnel and leave it running. We use
8601 on the laptop so it does not clash with a local IDSS on 8501.

```powershell
aws ssm start-session --target $id --document-name AWS-StartPortForwardingSession --parameters "portNumber=8501,localPortNumber=8601"
```

Open `http://localhost:8601` and press **Demo Mode**.

| Check | How | Expected |
|---|---|---|
| The app works | One full Demo Mode run | A finished report that downloads |
| The firewall is closed | `aws ec2 describe-security-groups --group-ids $sg --query "SecurityGroups[0].IpPermissions"` | `[]` |
| Auto-stop is set | On the server: `systemctl list-timers idss-autostop.timer` | A time within 4 hours of the start |
| Data survives | Stop, start, reopen the app | The run is still there |
| Memory | On the server, during training: `sudo docker stats` | Write down the highest total |

**First measurement, 1 January 2027:** one Demo Mode run (3,000 rows, fast mode, 3 models, no LLM) took about 20
seconds. The two containers peaked at **429 MB** together, and the whole server at 1.1 GB of its 7.6 GB.

**Large test, same day:** a made-up 47 MB file (540,000 rows, 12 columns) in full mode, no LLM. It took about 19 minutes
and trained 5 of the 6 planned models before the time budget ended. The two containers peaked at **1.5 GB** together and
the whole server at **2.0 GB**. So 4 GB looks enough for files like ours. Files with many more columns, or with an LLM,
were not tested.

**Decision: stay on `m7i-flex.large` for now.** The large test is close to the 50 MB upload limit and stayed under 2.5 GB,
so `c7i-flex.large` (4 GB) would probably work. But at 60 hours it saves only about $1 a month, and credits pay the bill
today. Look again when the Free plan ends, and test a run with an LLM first.

## 9. Every day

Find the server and start it. IDSS starts by itself:

```powershell
$id = aws ec2 describe-instances --filters Name=tag:Name,Values=idss Name=instance-state-name,Values=running,stopped --query "Reservations[0].Instances[0].InstanceId" --output text
```

```powershell
aws ec2 start-instances --instance-ids $id
```

Then open the tunnel from section 8. When you finish:

```powershell
aws ec2 stop-instances --instance-ids $id
```

- **Closing the tunnel does not stop the server.** Only the command above, or the 4-hour timer, does.
- **Long training?** The timer does not wait for it. Cancel it until the next start, on the server:
  `sudo systemctl stop idss-autostop.timer`. Then you must stop the server yourself.
- **New code?** On the server: `cd /opt/idss && sudo git pull`, then the `up --build -d` command.
- **Security updates,** about once a month, on the server: `sudo apt-get update && sudo apt-get upgrade -y`.

## 10. Backup (optional, up to $1.50 a month)

Stop the server first, then copy its disk. We pay only for the blocks that hold data.

```powershell
$vol = aws ec2 describe-instances --instance-ids $id --query "Reservations[0].Instances[0].BlockDeviceMappings[0].Ebs.VolumeId" --output text
```

```powershell
aws ec2 create-snapshot --volume-id $vol --description "IDSS backup"
```

## 11. Remove everything

**This deletes the server, its disk and all runs on it. It cannot be undone.** Download your reports or make a snapshot
first.

```powershell
aws ec2 terminate-instances --instance-ids $id
```

```powershell
aws ec2 wait instance-terminated --instance-ids $id
```

```powershell
aws ec2 delete-security-group --group-id $sg
```

Snapshots are not deleted with the server and keep costing money. List ours with
`aws ec2 describe-snapshots --owner-ids self`. The role and the budget are free, so they can stay.

## 12. Order of work and approvals

| Step | Creates | Cost | Needs a "yes" |
|---|---|---|---|
| A | Budget and 3 email alerts | Free | Yes |
| B | Role, instance profile, firewall | Free | Yes |
| C | Server, disk, public IP | $0.11 per hour + $2.74 a month | Yes |
| D, E | Nothing new on AWS | Included in C | No |
| Backup | Snapshot | Up to $1.50 a month | Yes |
| Remove | Deletes the server and its data | Ends the cost | Yes |

**Already checked, without creating anything:** the server type is offered in all three Mumbai zones and allowed on our
Free plan, and an AWS dry run accepted this server and the firewall.
**Checked on the real server:** the first build and start took about 2 minutes, both containers are healthy, containers
cannot reach the server's AWS credentials, and the 4-hour timer is set again after a stop and start. When idle, the two
containers use about 300 MB together. The tunnel works, and a Demo Mode run finished through it. After a stop
and start, IDSS came back by itself with the run and its PDF report. **Not checked yet:** the timer really stopping the
server.

## Sources

- [EC2 Free Tier: allowed server types](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html)
- [What we pay when a server is stopped](https://docs.aws.amazon.com/cost-management/latest/userguide/coh-stop-idle-resources.html)
- [Session Manager: start a session and forward a port](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-sessions-start.html)
- [Use Systems Manager instead of SSH](https://docs.aws.amazon.com/prescriptive-guidance/latest/aws-startup-security-baseline/wkld-06.html)
- [AWS Budgets pricing](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/) and
  [how often budgets update](https://docs.aws.amazon.com/help-panel/cost-management/latest/console/hp-budget-details.html)
