# Cloud notes 02: AWS EC2

Step 2 of 6 on our way to AWS. Goal: understand every AWS part that our server uses. The exact commands are in the
[EC2 plan](02-ec2-plan.md); questions to practise are in [02-aws-ec2-interview.md](02-aws-ec2-interview.md).

Real IDs never go into these notes. We write placeholders: `<INSTANCE_ID>`, `<ACCOUNT_ID>`, `<SECURITY_GROUP_ID>`,
`<VOLUME_ID>`, `<PUBLIC_IP>`.

| Part | Ours |
|---|---|
| Region | `ap-south-1` (Mumbai) |
| Server | One EC2 instance named `idss`, type `m7i-flex.large` (2 vCPU, 8 GB) |
| System (AMI) | Ubuntu 24.04, x86_64 |
| Disk (EBS) | 30 GB gp3, encrypted |
| IAM role | `idss-ec2-role`, with `AmazonSSMManagedInstanceCore` only |
| Security group | `idss-sg`, no inbound rules |
| Access | Session Manager, no SSH |

```text
 laptop                       AWS, ap-south-1
┌─────────────┐              ┌───────────────────────────────────────┐
│ browser     │              │ security group: nothing allowed in    │
│ AWS CLI     │              │ ┌───────────────────────────────────┐ │
└──────┬──────┘              │ │ EC2 instance (Ubuntu + Docker)    │ │
       │                     │ │   ui + api containers             │ │
       ▼                     │ │   SSM Agent ── uses ── IAM role   │ │
┌─────────────────┐          │ └──────┬─────────────────┬──────────┘ │
│ Session Manager │◀─────────┼────────┘                 │            │
└─────────────────┘ outbound │                     EBS disk, 30 GB   │
                             └───────────────────────────────────────┘
```

## 1. EC2

**EC2** (Elastic Compute Cloud) rents virtual machines. One virtual machine is called an **instance**. We choose its
size and system, and pay while it runs. AWS looks after the building, the hardware and the virtualisation. We look after
everything inside: updates, Docker, our app and our data.

Our instance runs the same Docker Compose setup as our laptops ([note 01](01-docker.md)).

**User data** is a script that runs once, at the first start. Ours installs Docker, downloads the code and sets the
4-hour switch-off timer.

## 2. AMI

An **AMI** (Amazon Machine Image) is the template for the first disk of a server: the operating system plus anything
already installed. It is to an instance what a Docker image is to a container.

- We use the official Ubuntu 24.04 AMI, because Ubuntu has Docker Compose as a normal package.
- An AMI ID belongs to one Region, and new versions come out often. So we do not write an ID in our command. We ask AWS
  for the current one with a `resolve:ssm:...` name.
- The AMI must match the processor. Ours is x86_64 (Intel).

## 3. Instance types

How to read `m7i-flex.large`:

| Piece | Meaning |
|---|---|
| `m` | Family: general purpose. `c` = more CPU for each GB of memory, `r` = more memory, `t` = small and burstable |
| `7` | Generation |
| `i` | Intel processor |
| `-flex` | Cheaper version: each vCPU has a 40% baseline and can go up to full speed most of the time |
| `large` | Size |

The two types we compared, both allowed on our Free plan:

| | `m7i-flex.large` | `c7i-flex.large` |
|---|---|---|
| vCPU | 2 | 2 |
| Memory | 8 GB | 4 GB |
| Price per hour in Mumbai | $0.10075 | $0.08479 |
| 60 hours a month | $6.05 | $5.09 |

**What we measured on 1 January 2027:**

| Test | Two containers, peak | Whole server, peak |
|---|---|---|
| Demo Mode: 3,000 rows | 429 MB | 1.1 GB |
| Large: 47 MB file, 540,000 rows, 12 columns, full mode | **1.5 GB** | **2.0 GB** |

IDSS accepts files up to 50 MB, so the large test is close to our biggest file by size.

**Our decision: stay on `m7i-flex.large` for now.** 4 GB would probably be enough, but it saves only about $1 a month,
and credits pay our bill today. We have not tested files with many more columns, or runs with an LLM. The server also has
no swap, so if memory runs out, Linux stops a process. We look at this again when the Free plan ends.

To change the type, the server must be stopped. The disk and the data stay.

## 4. EBS

**EBS** (Elastic Block Store) is the server's disk. It is separate from the machine and connected over the AWS network.
That is why our data is still there after a stop and a start.

- **gp3** is the normal SSD type.
- **Encrypted:** AWS encrypts the data on the disk, and we do not have to do anything in the app.
- **We pay for the full 30 GB all the time,** also when the server is stopped or the disk is half empty.
- **A disk lives in one Availability Zone** (one of the separate data centre groups in a Region).
- **Delete on termination is on:** if we terminate the server, this disk is deleted too.
- A **snapshot** is a backup of the disk. We have none yet.

Our runs are in the Docker volume `idss_workspace`, and that volume is a folder on this disk.

## 5. IAM role

**IAM** decides who may do what in AWS. A **role** is a set of permissions that somebody or something can use for a
while. It has no password. AWS gives short-lived keys that change automatically.

Our server has a role, so there are no AWS keys in files on the server. It has two parts:

| Part | Question | Ours |
|---|---|---|
| Trust policy | Who may use this role? | Only the EC2 service |
| Permissions policy | What may it do? | `AmazonSSMManagedInstanceCore`: the basics for Session Manager |

This is **least privilege**: only what is needed. The server cannot open S3 buckets or start other servers.
An **instance profile** is the holder that connects a role to an instance.

**Protecting the role's keys.** Programs on the server get the keys from a special local address, the instance metadata
service (IMDS). IDSS can run code written by an LLM, so our containers must not reach it. We require the newer version
(IMDSv2) and set the hop limit to 1, so the answer does not reach a container on a Docker network. We tested this from
the API container: blocked.

## 6. Security groups

A **security group** is a firewall around the instance.

- It has only *allow* rules. What is not allowed is blocked.
- It is **stateful**: if a connection out is allowed, its answers may come back in.
- Ours has **no inbound rules** and allows everything outbound.

So the server has a public IP address while it runs, but nobody on the internet can open a connection to it. It needs
the address only to go out, for packages and for Session Manager. This matters because IDSS has no login.

There is a second layer: Docker publishes both ports on `127.0.0.1`, so the app listens only inside the server.

## 7. Session Manager

**Session Manager** opens a shell on the server without SSH. A small program on the server, the **SSM Agent**, connects
*out* to AWS. Our laptop also connects to AWS, and AWS joins the two.

| | SSH | Session Manager |
|---|---|---|
| Open port | 22 | None |
| Key file | Yes, and we must protect it | None |
| Who may connect | Whoever has the key | Whoever has the AWS permission |
| Record of who connected | We set it up | Session start is in CloudTrail; typed commands only if we turn on logging |

Open a shell:

```powershell
aws ssm start-session --target <INSTANCE_ID>
```

Open the app through a tunnel, then go to `http://localhost:8601`:

```powershell
aws ssm start-session --target <INSTANCE_ID> --document-name AWS-StartPortForwardingSession --parameters "portNumber=8501,localPortNumber=8601"
```

It needs three things: the agent running, the IAM role, and a way out to AWS.

## 8. Stop vs terminate

| | Reboot | Stop | Terminate |
|---|---|---|---|
| Can we use it again? | Yes | Yes, with start | **No, never** |
| Our EBS disk | Kept | Kept | **Deleted** |
| Memory (RAM) | Lost | Lost | Lost |
| Automatic public IP | Same | Released, a new one at start | Released |
| We pay for the server | Yes | No | No |
| We pay for the disk | Yes | **Yes** | No |

**Every day we stop. We terminate only when we want to remove everything.**

After a start, IDSS comes back by itself, because Docker starts with the server and the containers have
`restart: unless-stopped`. We tested this: the old run and its PDF were still there.

Two things protect us when we forget: a timer powers the server off 4 hours after each start, and our setting
`instance-initiated-shutdown-behavior stop` makes that a stop, not a terminate. We have checked that the timer is set,
but have not yet waited 4 hours to see it work.

## 9. Costs

Prices for Mumbai, read on 1 January 2027, in USD, before tax.

| Part | Price | When |
|---|---|---|
| Server | $0.10075 per hour | While it runs |
| Public IP address | $0.005 per hour | While it runs |
| Disk, 30 GB | $2.74 a month | Always, until we delete it |
| Role, security group, budget alerts, Session Manager to EC2 | Free | |

| Use | Cost a month |
|---|---|
| Always stopped | $2.74 |
| Our plan, 60 hours | $9.08 |
| Never stopped | $79.93 |

**Budget:** `idss-monthly`, $15 a month. It sends an email at 50% and 80% of real cost, and when AWS predicts more than
100%. Credits are not counted in it, so we see the true cost. **A budget only sends emails. It does not stop the
server.**

**Free plan:** our credits pay for this until 1 July 2027, or until they are used up.

## 10. Common problems

| Problem | Likely reason | What to do |
|---|---|---|
| `TargetNotConnected` from Session Manager | Server stopped, still starting, or has no role | Check the state, wait a minute, check the role |
| The browser cannot open `localhost:8601` | The tunnel is closed | Start the tunnel again and keep its window open |
| The server stopped by itself | The 4-hour timer | Start it again |
| The public IP changed | Normal after a stop and start | Nothing: we do not use the IP |
| `InsufficientInstanceCapacity` at start | AWS has no free machine of this type in that zone now | Try again later |
| `ExpiredToken` or a login error | The laptop's AWS login ended | `aws login --profile idss` |

## Sources

- [How stop and start work](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/how-ec2-instance-stop-start-works.html)
- [What we pay when a server is stopped](https://docs.aws.amazon.com/cost-management/latest/userguide/coh-stop-idle-resources.html)
- [M7i and M7i-flex](https://aws.amazon.com/ec2/instance-types/m7i/) and [C7i and C7i-flex](https://aws.amazon.com/ec2/instance-types/c7i/)
