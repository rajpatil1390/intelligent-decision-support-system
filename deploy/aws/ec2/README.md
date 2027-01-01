# IDSS on AWS EC2: setup files

The full steps, costs and reasons are in the [EC2 plan](../../../docs/cloud-notes/02-ec2-plan.md).

| File | Job |
|---|---|
| `user-data.sh` | The script our server ran once, as root, at its first start: 4-hour switch-off, Docker, our code |
| `idss-autostop.service` | Powers the server off |
| `idss-autostop.timer` | Starts that service 4 hours after every boot |
| `idss.ps1` | Helper for our laptops: `status`, `start`, `tunnel`, `stop` |

`user-data.sh` writes the two `idss-autostop` files itself, because it runs before our code is on the server. The separate
copies are here to read. **If you change one, change `user-data.sh` too.** A change here does not reach a server that
already exists.

Daily use, from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\aws\ec2\idss.ps1 start
```

```powershell
powershell -ExecutionPolicy Bypass -File deploy\aws\ec2\idss.ps1 tunnel
```

```powershell
powershell -ExecutionPolicy Bypass -File deploy\aws\ec2\idss.ps1 stop
```

The helper finds the server by its tag `Name=idss`. To choose one yourself, add `-InstanceId <INSTANCE_ID>`. Never commit
real IDs, keys or email addresses.
