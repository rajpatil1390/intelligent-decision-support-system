# AWS EC2 interview questions, based on our setup

Try to answer before you read the answer. Details: [02-aws-ec2.md](02-aws-ec2.md).

**1. What is EC2, and what do you use it for?**
EC2 rents virtual machines by the second or hour. We run one instance in Mumbai with Docker Compose: a Streamlit UI and a
FastAPI backend that trains ML models. AWS manages the hardware; we manage the system, Docker and the app.

**2. What is an AMI?**
The template for a server's first disk: operating system plus installed software. We use the official Ubuntu 24.04 AMI.
AMI IDs differ by Region and change with each release, so our command looks up the current one through an SSM public
parameter.

**3. What does `m7i-flex.large` mean?**
`m` is general purpose, `7` the generation, `i` Intel, `flex` the cheaper version with a 40% CPU baseline that can go to
full speed most of the time, and `large` the size: 2 vCPU and 8 GB.

**4. How did you choose the instance size?**
We measured. A 47 MB file with 540,000 rows, close to our 50 MB upload limit, peaked at 1.5 GB for the containers and
2.0 GB for the whole server. 4 GB would probably work, but it saves only about $1 a month at 60 hours, and we have not
tested LLM runs or very wide files. So we stay on 8 GB for now.

**5. How would you change the instance type?**
Stop the instance, change the type, start it. The EBS disk and its data stay. The new type must fit the AMI's processor
architecture; both of our candidates are x86_64. The automatic public IP changes, which does not matter to us.

**6. What is EBS, and how is it different from instance store?**
EBS is a network disk that lives separately from the machine, so data survives a stop. Instance store is a disk inside
the physical host, and its data is lost on a stop. We have one encrypted 30 GB gp3 EBS volume and no instance store.

**7. What is the difference between stop and terminate?**
Stop is like switching off: the disk stays and we can start again. Terminate deletes the instance for ever, and our disk
too, because `DeleteOnTermination` is true. We stop every day and terminate only to remove everything.

**8. What do you still pay for when the instance is stopped?**
The disk: $2.74 a month for 30 GB. The server and its automatic public IP cost nothing while it is stopped. An Elastic IP
would still cost money, but we have none.

**9. What happens to the public IP address after a stop and start?**
The automatic address is released and we get a new one. An Elastic IP would stay the same. We do not need one, because we
connect through Session Manager with the instance ID, not with the IP.

**10. What is an IAM role, and why not put access keys on the server?**
A role gives temporary keys that AWS changes automatically. Access keys in a file live long and can leak through Git, a
backup or a break-in. Our server has the role `idss-ec2-role` and no stored AWS keys.

**11. What is the difference between a trust policy and a permissions policy?**
The trust policy says *who* may use the role: for us, only `ec2.amazonaws.com`. The permissions policy says *what* it may
do: for us, only `AmazonSSMManagedInstanceCore`.

**12. What is an instance profile?**
The holder that attaches a role to an EC2 instance. The console makes it for you; with the CLI we created
`idss-ec2-profile` and added the role to it ourselves.

**13. What is a security group? What are your rules?**
A firewall around the instance with allow rules only. Ours has no inbound rules and allows all outbound traffic. IDSS has
no login, so nobody on the internet should be able to reach it.

**14. Security groups are stateful. What does that mean?**
If a connection is allowed in one direction, its answers are allowed back automatically. Our server can download packages
with no inbound rule. A network ACL is stateless: it works on the subnet and needs rules for both directions.

**15. If there are no inbound rules, how do you connect?**
With Session Manager. The SSM Agent on the server makes an outbound connection to AWS, our laptop connects to AWS too,
and AWS joins them. For the app we use port forwarding: port 8601 on the laptop goes to port 8501 on the server.

**16. Why Session Manager and not SSH?**
No open port 22, no key file to lose, and access is controlled by IAM. CloudTrail records who started a session. What was
typed is recorded only if session logging is turned on, and we have not done that.

**17. What is IMDSv2, and why is your hop limit 1?**
The metadata service gives programs on the server the role's temporary keys. IMDSv2 asks for a session token first, which
helps against attacks that trick an app into calling that address. With a hop limit of 1 the token does not reach
containers on a Docker network. We want that, because IDSS can run LLM-written code. An app that needs AWS from inside a
container would often need a hop limit of 2.

**18. How do you control the cost?**
We stop the server after use, and a timer switches it off 4 hours after each start. A $15 monthly budget sends emails at
50% and 80% of real cost and at 100% of predicted cost. A budget only informs: it does not stop anything, and its data can
be some hours late.

**19. How does the app come back after a restart, and is the data safe?**
Docker starts with the server, and the containers have `restart: unless-stopped`. The data is in a Docker volume on the
EBS disk. We tested a stop and start, and the run and its PDF were still there. But it is one disk without a backup, so
the next improvement is a snapshot.

**20. What are the weak points of this setup, and what would you change for production?**
One server in one Availability Zone means one failure stops everything, and somebody must start it by hand. For real users
we would add login and HTTPS behind a load balancer, move SQLite to a managed database and files to S3, run training in
separate workers, and add backups and monitoring. For two people learning AWS, one private server is simpler and cheaper.
