# SINDEN-BETA — 546B Dense Neural Model

Independent decoder-only Transformer research scaffold.

**Important:** this repository defines a 546B-class architecture target and the engineering scaffolding around it. It does not contain trained 546B weights. The default configuration is intended for metadata/meta-device inspection, not ordinary RAM/GPU allocation.

## Target

- Model family: decoder-only Dense Transformer
- Target parameters: approximately 546 billion
- Architecture: Dense attention + SwiGLU feed-forward blocks
- Training strategy: hybrid (foundation-weight initialization/conversion where compatible, followed by continued pretraining and supervised fine-tuning)
- Agent layer: planner with explicit tool allowlists and approval gates
- Checkpoints: sharded safetensors (distributed checkpoint integration is a deployment task)

## Reality check: memory

Approximate weight storage for 546B parameters:
- BF16/FP16: 1.092 TB decimal (about 993 GiB)
- INT8: 546 GB decimal
- INT4: 273 GB decimal, before quantization metadata and runtime overhead

Training requires substantially more memory for gradients, optimizer states, activations, and communication buffers. A multi-node GPU cluster and high-speed networking are required. Codespaces is suitable for editing, unit tests, configuration validation, and small-scale prototypes, not full 546B training.

## Quick start (development)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/inspect_model.py --config configs/sinden_beta_546b.json
pytest
uvicorn sinden_beta.api:app --host 0.0.0.0 --port 8000
```

The inspection script constructs the model on PyTorch's `meta` device. This creates tensor metadata without allocating the model's actual weights.

## Project structure

```text
SINDEN-BETA/
├── configs/
│   └── sinden_beta_546b.json
├── scripts/
│   ├── inspect_model.py
│   └── train.py
├── sinden_beta/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── checkpoint.py
│   ├── training.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── policy.py
│   │   └── planner.py
│   └── api.py
├── tests/
│   ├── test_config.py
│   └── test_agent_policy.py
├── .env.example
└── pyproject.toml
```

## Hybrid training phases

1. **Foundation initialization:** import compatible pretrained weights only after checking tokenizer, vocabulary, tensor shapes, positional encoding, and architecture compatibility. A model with different shapes cannot be loaded by simply changing its name.
2. **Continued pretraining:** train on licensed, curated text/code data with documented provenance.
3. **Supervised fine-tuning:** train instruction-following behavior on reviewed examples.
4. **Preference/safety tuning:** evaluate helpfulness, calibration, privacy, and safe tool use.
5. **Evaluation:** track perplexity, task benchmarks, regression tests, hallucination rates, and tool-call correctness.

## Run the API

```bash
uvicorn sinden_beta.api:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health`
- `GET /v1/model`
- `POST /v1/agent/plan`

The agent endpoint returns a plan only. It does not execute shell commands, access files, send messages, or perform external actions. Add individual tools only with narrow schemas, authentication, logging, and human approval for consequential actions.

## Training

`scripts/train.py` is a guarded starter loop. It refuses to allocate the 546B configuration unless explicitly overridden and run in a correctly provisioned distributed environment. Do not use `--allow-large-allocation` on a laptop, phone, free notebook, or Codespaces instance. The starter loop expects tokenized `.pt` batches and is not a turnkey 546B training system.

## License and data

Before training or distributing a model, verify the license of every foundation checkpoint and dataset. Preserve attribution and comply with data, privacy, and redistribution terms.


## MongoDB integration

SINDEN-BETA can persist long-term memories and conversation messages in MongoDB.

1. Create a MongoDB Atlas cluster and database user.
2. Add your deployment IP/network access rule in Atlas. For production, prefer the narrowest possible IP range rather than `0.0.0.0/0`.
3. Copy `.env.example` to `.env`, then set `MONGODB_URI`, `MONGODB_DATABASE`, and a strong `SINDEN_API_KEY`.
4. Install updated dependencies: `pip install -e ".[dev]"`.
5. Restart the API. `GET /health` reports MongoDB connection status.

Collections:
- `memories`: user-scoped persistent notes/context
- `conversations`: chat messages grouped by session
- `agent_states`: persisted agent state

Example requests (replace the API key):
```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/v1/memory \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"user_id":"demo","content":"SINDEN-BETA memory test","kind":"note"}'

curl "http://localhost:8000/v1/memory/demo" \
  -H "X-API-Key: YOUR_API_KEY"

curl -X POST http://localhost:8000/v1/conversations \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"session_id":"demo-session","user_id":"demo","role":"user","content":"Hello SINDEN"}'
```

Do not put the Atlas URI or API key in source code, screenshots, public GitHub commits, or client-side apps. Use the platform's secret/environment-variable settings on Railway or other hosts. The database stores text and metadata, not model weight tensors.


## Firebase integration

Firebase Admin SDK is used server-side for Firestore. MongoDB remains the primary store for memory and conversation history; Firestore stores user profile documents, agent state, and event records.

### Configure Firebase

1. Create a project at https://console.firebase.google.com/.
2. Enable Cloud Firestore and create a database.
3. In Project settings > Service accounts, generate a private key for a trusted server environment.
4. Store the service-account JSON securely as `FIREBASE_SERVICE_ACCOUNT_JSON` in your hosting provider's secrets. Set `FIREBASE_PROJECT_ID` to your Firebase project ID.
5. Install dependencies with `pip install -e ".[dev]"` and restart the API.

For local development only, you can use `GOOGLE_APPLICATION_CREDENTIALS=/secure/path/service-account.json`. Never commit service-account keys to GitHub or put them in browser/mobile client code. Restrict Firestore access with IAM, validate user identity, and use Firebase Authentication ID-token verification before exposing user-specific endpoints publicly. The current API key is a server-side gate, not Firebase end-user authentication.

### Firebase endpoints

All endpoints require `X-API-Key` when `SINDEN_API_KEY` is configured:
- `GET /v1/firebase/status`
- `PUT /v1/firebase/users/{user_id}`
- `GET /v1/firebase/users/{user_id}`
- `PUT /v1/firebase/agent-state/{user_id}`
- `GET /v1/firebase/agent-state/{user_id}`
- `POST /v1/firebase/events`
- `GET /v1/firebase/events/{user_id}`

Firestore collections:
- `sinden_users`
- `sinden_agent_states`
- `sinden_events`

Firestore is not a replacement for model checkpoint storage. Keep large model weights in suitable object storage or distributed checkpoint infrastructure.


## Distributed nodes, compressed packages, and ngrok

### What "quantum-ready" means here

The package uses Zstandard (`.tar.zst`) for lossless data compression. This is classical compression, not quantum computing and not quantum data encoding. The network security is structured so a post-quantum key-establishment layer (for example, standardized ML-KEM) can be added and tested separately. This starter does **not** claim to implement quantum computing or post-quantum cryptography. Use HTTPS/TLS and protect API secrets now.

### Compress the project package

```bash
pip install -e ".[dev]"
python scripts/compress_package.py . --output sinden-beta-package.tar.zst --level 10
```

### Run the coordinator

Set the same strong `SINDEN_API_KEY` on coordinator and workers, then:

```bash
uvicorn sinden_beta.api:app --host 0.0.0.0 --port 8000
```

The initial node registry and task queue are in-memory and suitable for a prototype. They reset when the coordinator restarts and are not a production distributed scheduler. Persistent queue/leases should be added before production.

### Expose the coordinator with ngrok (development)

Install ngrok from https://ngrok.com/download and authenticate it:

```bash
ngrok config add-authtoken YOUR_NGROK_AUTHTOKEN
ngrok http 8000
```

Copy the HTTPS forwarding URL, for example `https://your-name.ngrok-free.app`. Do not assume the example URL is real. Configure each worker:

```bash
export SINDEN_COORDINATOR_URL="https://YOUR-ACTUAL-NGROK-DOMAIN"
export SINDEN_API_KEY="same-strong-secret-as-coordinator"
export SINDEN_NODE_ID="gpu-node-01"
python scripts/run_node.py
```

On Windows PowerShell use `$env:NAME="value"` instead of `export`.

For a worker behind its own NAT, it only needs outbound HTTPS to the coordinator; no inbound tunnel is required. If you need to expose a worker service, create a separate tunnel for that worker and set `SINDEN_NODE_PUBLIC_URL`.

### Test node registration and tasks

```bash
curl -H "X-API-Key: YOUR_SECRET" https://YOUR-ACTUAL-NGROK-DOMAIN/v1/nodes

curl -X POST \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_SECRET" \
  -d '{"task_type":"health_check","payload":{}}' \
  https://YOUR-ACTUAL-NGROK-DOMAIN/v1/tasks
```

The worker only accepts two built-in safe task types: `health_check` and `model_metadata`. It does not execute arbitrary shell commands or downloaded code.

### Important scale limitation

This creates a prototype control plane for node registration and safe task dispatch, not distributed 546B model training or tensor-parallel inference. Real model distribution requires GPU-aware scheduling, NCCL/RDMA networking, sharded checkpoints, persistent task leases, retry logic, observability, and a high-bandwidth low-latency network. ngrok is useful for development/control-plane access; it is not a substitute for a high-performance GPU fabric.


## OpenTunnel.net integration (optional)

SINDEN-BETA keeps the existing ngrok, MongoDB, and Firebase integrations.
OpenTunnel.net is added as an optional network layer:

- **WireGuard**: use a WireGuard profile generated from your OpenTunnel.net account
  for private connectivity where the provider's peer configuration allows node-to-node
  routing. Install the profile on each participating node. The helper does not create
  peers or configure provider-side routing for you.
- **SSH SOCKS5**: optional outbound proxy for tools that support SOCKS5. This is not
  a public API URL and does not create a private node mesh.
- **Public API**: keep ngrok as the public HTTPS ingress. OpenTunnel.net's standard SSH
  tunnel account is not documented as a managed reverse-HTTP tunnel with a stable public
  URL, so this package does not pretend it can replace ngrok for that purpose.

### WireGuard setup

1. Create/download your own WireGuard configuration from OpenTunnel.net.
2. On a Linux node, install WireGuard tools (`wg` and `wg-quick`).
3. Copy the profile to `/etc/wireguard/sinden.conf` and restrict its permissions:
   `sudo chmod 600 /etc/wireguard/sinden.conf`
4. Run:
   `python scripts/opentunnel_wireguard.py check`
   `python scripts/opentunnel_wireguard.py up`
   `python scripts/opentunnel_wireguard.py status`
5. Repeat with the provider-issued profile for each node. Do not reuse one private
   key/profile across multiple nodes unless the provider explicitly supports it.

To disconnect:
`python scripts/opentunnel_wireguard.py down`

### Optional SSH SOCKS5 setup

Set `OPENTUNNEL_SSH_HOST`, `OPENTUNNEL_SSH_USER`, `OPENTUNNEL_SSH_PORT`, and optionally
`OPENTUNNEL_SSH_KEY` using the SSH account details shown in your OpenTunnel.net dashboard.
Then run:
`python scripts/opentunnel_ssh_socks.py`

The local SOCKS5 listener defaults to `127.0.0.1:1080`. Keep it bound to loopback;
do not expose it to the public internet. Stop it with Ctrl+C.

### Security and limitations

- Never commit WireGuard `.conf` files, SSH private keys, SSH passwords, MongoDB URIs,
  Firebase service-account JSON, or API keys to Git.
- WireGuard peer-to-peer reachability depends on the exact profile and server-side
  routing supplied by OpenTunnel.net; verify node addresses and routes before relying on it.
- ngrok remains the public API endpoint in this setup. OpenTunnel.net is the optional
  VPN/SSH connectivity layer, not a guaranteed public reverse tunnel.
- The distributed task registry remains an in-memory prototype and is not a production
  persistent scheduler.
