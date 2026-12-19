English · [한국어](README.ko.md)

# RemoteWorker

ComfyUI custom nodes for transferring conditioning between runtimes and delegating encoding or prompt generation to another ComfyUI instance.

The peer runs the encoder or prompt model. The calling runtime receives conditioning, latent data, or text and continues its own workflow. Sampling stays on the calling runtime. Optional Remote VAE Decode nodes send sampled latents back to a peer for final image/video or audio decoding.

## Nodes

```mermaid
flowchart TB
    Input["Text · reference images"] --> Remote["Remote ComfyUI<br/>CLIP · VAE encoding"]
    Remote --> Result["Conditioning · Latent"]
    Result --> Local["Calling ComfyUI<br/>Sampling · decoding"]
```

| Node | Purpose / output |
| --- | --- |
| Save Conditioning / Load Conditioning | Save CPU `.cond` files and load them in another runtime. Upload, drag-and-drop, and paste are supported for loading. |
| Remote Conditioning | Run CLIP encoding on a peer and return `CONDITIONING`. |
| Remote MiniMax H3 Reference Encode | Encode image, video, and audio references; return `CONDITIONING` and `LATENT`. |
| Remote MiniMax H3 Image to Video | Encode text and optional first/last frames; return `CONDITIONING` and `LATENT`. |
| Remote Prompt Enhancer | Generate a prompt using a peer-managed profile and optional image/video references; return `STRING`. |
| Remote Qwen Image 2.1 | Run text, reference-image, and VAE encoding on a peer; return positive conditioning, negative conditioning, and latent data. |
| Remote VAE Decode / Audio | Decode sampled latents on a peer; lossless CPU IMAGE/AUDIO return. |
| Remote VAE Warmup | Queue a tiny dummy decode; return a completion ticket and unchanged passthrough input. |
| Remote VAE Selector | Select a VAE name for connected remote nodes. |

The package also registers artifact-saving nodes and an internal Qwen worker used by remote workflows.

## Installation

Use the Python environment and dependencies of your ComfyUI installation.

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/pollux-o4/RemoteWorker.git
```

Restart ComfyUI after installation. For remote execution, install RemoteWorker on both the calling runtime and the peer. The peer also needs the model files and compatible nodes required by the selected adapter; RemoteWorker does not download them.

## Usage

### Transfer conditioning files

1. Connect an encoder to **Save Conditioning** in the producing runtime.
2. Transfer the resulting `.cond` file to the consuming runtime's `input/` directory, or upload it through **Load Conditioning**.
3. Connect **Load Conditioning** to the consuming workflow.

Use compatible text encoders and conditioning consumers on both sides. `.cond` and `.latent` files use PyTorch serialization; load only files from trusted runtimes.

### Use a remote adapter

1. Start the peer ComfyUI instance with the required models and nodes installed.
2. Add a remote adapter to the calling workflow and set `server_url` to the peer's HTTP(S) origin.
3. Refresh the peer's model or profile list where available, select the required options, and connect inputs.
4. Connect the returned conditioning, latent data, or text to the rest of the calling workflow.

Use an origin such as `http://127.0.0.1:8188`, without a path, query, fragment, or embedded credentials. Set the address to match your peer. Refresh model/profile lists after changing the peer address.

RemoteWorker does not add authentication or encryption to ComfyUI. Use a trusted network or a separately secured connection.

For a peer behind the `X-RW-Token` token gateway, map each normalized origin (`scheme://host[:port]`, lowercase, default port omitted) to its token in `~/.config/remoteworker/tokens.json` (or `RW_TOKENS_FILE`).
Example: `{"https://peer.example.com": "<token>", "http://127.0.0.1:8188": "<token>"}`.
`HttpComfyApi` attaches `X-RW-Token` automatically without storing tokens in workflow graphs, and reloads the file when its mtime changes.

## Documentation

- [Architecture and shared contracts](docs/ARCHITECTURE.md)
- [Local default overrides](docs/configuration.md)

## Development and verification

`main` is the integration branch; `user` contains validated changes. The collection repository tracks `user`.

Run tests in a ComfyUI Python environment. Node.js is required for JavaScript contract tests.
Point `mise run remoteworker:test` at that environment in an untracked `mise.local.toml`:

```toml
[env]
COMFYUI_DIR = "/path/to/ComfyUI"
COMFYUI_PYTHON = "/path/to/ComfyUI/venv/bin/python"
```

The native Qwen V3 schema test needs ComfyUI on `PYTHONPATH` and is otherwise skipped:

```sh
REMOTEWORKER_CONFIG="" PYTHONPATH=/path/to/ComfyUI:. python -m unittest discover -s tests -p test_remote_qwen_image21.py -q
```

### Shared-file video output

Set `REMOTEWORKER_SHARED_VAE_DIR` to the same absolute shared directory on both runtimes. Connect `Save Shared VAE Latent` to `Remote VAE Video (Shared File)`. The peer decodes and saves an H.264 MP4; the caller verifies the shared result before deleting the temporary latent. Failed inputs remain available for retry by `request_id`. Set `audio_vae_name` to decode the audio portion of a combined H3 latent, or supply an existing AUDIO to the save node. See the [storage and acknowledgment contract](docs/contracts/shared-video.md).
