# scDINO Nahual OCI image

Build the reproducible archive and load it into either container engine:

```console
nix build .#oci-image
podman load < result                         # or: docker load < result
```

The image is tagged `nahual/scdino:local` and listens on TCP port 5555.

```console
podman run --rm --device nvidia.com/gpu=all -p 5555:5555 \
  nahual/scdino:local
```

For Docker, replace the CDI device option with `--gpus all`. CPU operation is
supported. Run the end-to-end test from a host with Nahual and NumPy installed:

```console
NAHUAL_DEVICE=cpu python oci/smoke_test.py
```

The server uses a randomly initialized ViT unless `weights` names a mounted
checkpoint in the Nahual setup parameters. Mount trusted checkpoints read-only,
for example with `-v "$PWD/checkpoints:/models:ro"`, then set `weights` to the
corresponding `/models/...` path. PyTorch full checkpoints are pickle-based, so
do not load files from untrusted sources.
