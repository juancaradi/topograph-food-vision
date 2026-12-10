# Model assets: download, configure and verify

[Installation](INSTALLATION.md) · [Configuration](CONFIGURATION.md) · [Troubleshooting](TROUBLESHOOTING.md)

TopoGraph uses external pretrained models. The repository does not redistribute weights. The instructions below target the model families and file layout used by Portability V1. Follow provider terms; do not replace files with arbitrary checkpoints. This is a documented acquisition procedure, not a claim that a newly downloaded revision has already passed inference tests.

## 1. Asset registry and permissions

| Expert | Default local path (relative to repository) | Provider / requirements | Approx. reference size |
|---|---|---|---:|
| SAM3 | `models/sam3/sam3.pt` | [Meta SAM3](https://huggingface.co/facebook/sam3); gated access and model-specific terms | 3.45 GB |
| YOLOE | `models/yoloe/yoloe-11s-seg.pt` | [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe/); review [licensing](https://www.ultralytics.com/license) | 28 MB |
| MobileCLIP | `models/yoloe/mobileclip_blt.ts` | Auxiliary text encoder for YOLOE-11, distributed through Ultralytics; review applicable terms | 600 MB |
| Mask2Former | `models/mask2former/foodseg103/mask2former/` | [foodseg-models](https://huggingface.co/mericberktas/foodseg-models); **no explicit weights license specified**. Obtain authorization from the provider and respect dataset/backbone terms | 190 MB |
| SigLIP2 | `models/siglip2/siglip2-base-patch16-224/` | [Google SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224); model card lists Apache-2.0 | ~1.54 GB with processor |
| Qwen4 | Managed by Ollama outside the repository | [Ollama Qwen4](https://ollama.com/library/qwen4:35b-a3b-q4_K_M); exact model tag and applicable terms | ~36–37 GB |
| YOLOE prompt-free | `models/yoloe/yoloe-11s-seg-pf.pt` | Same family, **optional**; not present in the reference installation | Not recorded |

Sizes use decimal GB/MB, approximate; actual downloads may change. The historical checkpoint identities are documented in [MODEL_REFERENCE_SHA256.json](MODEL_REFERENCE_SHA256.json). Revision hashes and provider permissions matter: equal filenames do not establish identical checkpoints. This project does not grant rights to third-party weights or datasets. Public availability is not permission to reuse a model.

## 2. Prepare the download session

First complete the [Python installation](INSTALLATION.md#4-install-python-environments) and [local configuration](INSTALLATION.md#5-configure-the-local-machine). Open PowerShell at the repository root. All subsequent commands in this file assume the variables below exist in that session. They use the resolved configuration, including external absolute paths. Re-run this block if you open a new terminal or change configuration.

```powershell
$root = (Get-Location).Path
$bootstrap = Join-Path $root '.venv\Scripts\python.exe'
$cfg = & $bootstrap (Join-Path $root 'topograph_config.py') --json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or -not $cfg) { throw 'Invalid local configuration' }
$py = $cfg.paths.inference_python
$hf = Join-Path (Split-Path $py -Parent) 'hf.exe'
if (-not (Test-Path $hf)) { throw 'Hugging Face CLI not found; check inference setup' }
& $hf --help
```

The reference environment includes `huggingface_hub` 0.36.2. See its [CLI documentation](https://huggingface.co/docs/huggingface_hub/v0.34.4/guides/cli). The download examples below assume empty target folders or existing files you intend to verify. If you already have a working checkpoint, compare hashes first; do not overwrite it with an unverified revision. Use a new directory for a different revision and point `config.local.json` to it.

### Choosing a Hugging Face revision

The exact historical revision strings for SAM3, Mask2Former and SigLIP2 are not included in the public reference manifest; the local audit records hashes of the files and of two `revision.txt` files, not their contents. If a collaborator receives a known authorized revision from the team, use it instead of the current snapshot. The commands below resolve a current commit SHA and download that commit consistently, then record it. They do not imply that it is the historical revision. Compare the reference file hashes afterward. Do not use a branch name as the only provenance record for a scientific study.

## 3. SAM3 (geometric expert)

Open [Meta's model page](https://huggingface.co/facebook/sam3), sign in with your own Hugging Face account, read the terms and request access. Wait until access is granted before downloading. Create a read token at <https://huggingface.co/settings/tokens> and authenticate interactively. Do not paste tokens into configuration files or commit them.

```powershell
& $hf auth login
& $hf auth whoami
$samDir = Split-Path $cfg.models.sam3 -Parent
if ((Split-Path $cfg.models.sam3 -Leaf) -ne 'sam3.pt') { throw 'Use canonical SAM3 filename for this download' }
if (Test-Path -LiteralPath $cfg.models.sam3) { throw 'Existing SAM3 checkpoint: verify or choose another directory' }
New-Item -ItemType Directory -Path $samDir -Force | Out-Null
$samRev = (& $py -c "from huggingface_hub import HfApi; print(HfApi().model_info('facebook/sam3').sha)").Trim()
if ($LASTEXITCODE -ne 0 -or $samRev -notmatch '^[0-9a-f]{40}$') { throw 'Cannot resolve SAM3 revision' }
& $hf download facebook/sam3 sam3.pt --revision $samRev --local-dir $samDir
if ($LASTEXITCODE -ne 0) { throw 'SAM3 download failed' }
Set-Content -LiteralPath (Join-Path $samDir 'revision.txt') -Value $samRev -Encoding ascii -NoNewline
```

Use the filename `sam3.pt` in the configuration (or explicitly update the configured path if using another filename). This adapter uses Ultralytics SAM3SemanticPredictor and expects the `.pt` checkpoint, not the separate Transformers safetensors variant. Only load trusted checkpoints. Do not try to bypass the provider's access restrictions.

## 4. YOLOE-11s and MobileCLIP (geometric expert)

See [Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/) and the [official assets releases](https://github.com/ultralytics/assets/releases). Use the YOLOE-11 family, not YOLOE-26. The latter has a different text encoder. The pinned Ultralytics package includes a provider asset resolver. Its release lookup can change with upstream availability, so verify the resulting file hashes.

The following helper downloads a named provider asset into its configured directory. It does not load the neural model. Keep the canonical filenames for these downloads; if you change a configured filename, import the verified file into that path separately.

```powershell
function Get-YoloAsset([string]$Path, [string]$Name) {
    if ((Split-Path $Path -Leaf) -ne $Name) { throw 'Use the canonical asset filename' }
    $dir = Split-Path $Path -Parent
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    Push-Location $dir
    try {
        & $py -c "import sys; from ultralytics.utils.downloads import attempt_download_asset; print(attempt_download_asset(sys.argv[1]))" $Name
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Asset unavailable: $Name" }
    } finally { Pop-Location }
}
Get-YoloAsset $cfg.models.yoloe 'yoloe-11s-seg.pt'
Get-YoloAsset $cfg.models.mobileclip 'mobileclip_blt.ts'
# Optional, only if you want prompt-free experiments:
# Get-YoloAsset $cfg.models.yoloe_prompt_free 'yoloe-11s-seg-pf.pt'
```

The first YOLOE text-encoding call may install the auxiliary `ultralytics/CLIP` tokenizer package from GitHub. This is documented by Ultralytics; Git and internet access may be needed. If automatic installation fails, review the provider's installation instructions and, if you accept its terms, install into the **inference** environment:

```powershell
& $py -m pip install 'git+https://github.com/ultralytics/CLIP.git'
& $py -m pip check
```

Record the actual installed version/source for reproducibility; this auxiliary dependency is not currently locked by the project. TopoGraph sets the working directory to the configured MobileCLIP parent during text encoding. The filename must remain `mobileclip_blt.ts`. Preflight does not validate this tokenizer package or execute text encoding.

## 5. Mask2Former and SigLIP2

### Mask2Former (FoodSeg103, Swin-T)

The checkpoint card describes a FoodSeg103 Mask2Former variant in Hugging Face format. It explicitly states that no weights license has been specified. Before using the checkpoint, obtain authorization and check the terms of FoodSeg103 and pretrained backbones. Until permission is available, omit this step and treat full preflight / full M4 as incomplete. Do not substitute another network silently.

If authorized, download only the two required files rather than all checkpoints in the repository. The example downloads to a temporary local staging tree, then copies the specific files to the configured location. Use a new/empty target directory; the guard avoids replacing an existing checkpoint.

```powershell
$maskDir = $cfg.models.mask2former
if ((Test-Path (Join-Path $maskDir 'config.json')) -or (Test-Path (Join-Path $maskDir 'model.safetensors'))) { throw 'Existing Mask2Former files: verify or choose another directory' }
$maskRev = (& $py -c "from huggingface_hub import HfApi; print(HfApi().model_info('mericberktas/foodseg-models').sha)").Trim()
if ($LASTEXITCODE -ne 0 -or $maskRev -notmatch '^[0-9a-f]{40}$') { throw 'Cannot resolve Mask2Former revision' }
$stage = Join-Path $root ('.local/mask2former-download-' + $maskRev)
& $hf download mericberktas/foodseg-models foodseg103/mask2former/config.json foodseg103/mask2former/model.safetensors --revision $maskRev --local-dir $stage
if ($LASTEXITCODE -ne 0) { throw 'Mask2Former download failed' }
New-Item -ItemType Directory -Path $maskDir -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $stage 'foodseg103/mask2former/config.json') -Destination $maskDir
Copy-Item -LiteralPath (Join-Path $stage 'foodseg103/mask2former/model.safetensors') -Destination $maskDir
Set-Content -LiteralPath (Join-Path $maskDir 'revision.txt') -Value $maskRev -Encoding ascii -NoNewline
```

After verifying the destination, the download staging directory can be removed if you no longer need it. The adapter loads `Mask2FormerForUniversalSegmentation` locally and constructs its processor explicitly. It retains native region IDs and aggregated mask/class fields, not a food-name mapping. ID 0 as background remains a provisional assumption. No FoodSeg103 image dataset is required for this inference adapter. See [Experiments](EXPERIMENTS.md).

### SigLIP2 base patch16-224 (semantic expert)

Use the [Google model card and file list](https://huggingface.co/google/siglip2-base-patch16-224/tree/main). The adapter loads both the model and processor locally with `use_fast=False`; retain the tokenizer and processor assets. Download the seven model and processor files listed below:

```powershell
$sigDir = $cfg.models.siglip2
if (Test-Path (Join-Path $sigDir 'model.safetensors')) { throw 'Existing SigLIP2 checkpoint: verify or choose another directory' }
$sigRev = (& $py -c "from huggingface_hub import HfApi; print(HfApi().model_info('google/siglip2-base-patch16-224').sha)").Trim()
if ($LASTEXITCODE -ne 0 -or $sigRev -notmatch '^[0-9a-f]{40}$') { throw 'Cannot resolve SigLIP2 revision' }
& $hf download google/siglip2-base-patch16-224 config.json model.safetensors preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json --revision $sigRev --local-dir $sigDir
if ($LASTEXITCODE -ne 0) { throw 'SigLIP2 download failed' }
Set-Content -LiteralPath (Join-Path $sigDir 'revision.txt') -Value $sigRev -Encoding ascii -NoNewline
```

## 6. Qwen4 / Ollama

Install [Ollama](https://ollama.com/download/windows), which is a separate program. The configured model is `qwen4:35b-a3b-q4_K_M`, including vision support according to the provider. It is large; a download does not establish that your hardware can run it. For a remote server, the server administrator must obtain and host the model; the current client does not support embedding credentials in the URL. Use a trusted private network or a properly secured endpoint. Do not expose an unauthenticated Ollama service to the internet.

### Default installation and default model storage

Leave `ollama.executable` and `ollama.models_directory` as `null` in `config.local.json`. With the standard local Ollama server running:

```powershell
ollama --version
ollama pull qwen4:35b-a3b-q4_K_M
ollama list
```

### Custom storage or executable

For example, create `E:/AI/ollama-models` and set `ollama.models_directory` to that path; set `ollama.executable` to the actual executable path or keep it `null` if on PATH. Use `http://127.0.0.1:11434` as the local URL unless you intentionally choose a different port. First close the existing local Ollama tray application or stop the instance you own, since a second server cannot bind the same port. Do not delete previous model storage. Then launch the project server from the repository root:

```powershell
& .\scripts\start_ollama.ps1
```

Leave this terminal open. In a second terminal at the same repo root (repeat section 2 if needed):

```powershell
$env:OLLAMA_HOST = ([uri]$cfg.ollama.base_url).Authority
$ollama = $cfg.ollama.executable
if (-not $ollama) { $ollama = (Get-Command ollama -CommandType Application -ErrorAction Stop).Source }
& $ollama pull $cfg.ollama.model
& $ollama list
```

The **server** controls storage, not the client. `start_ollama.ps1` applies `OLLAMA_MODELS` and `OLLAMA_HOST` for its own server process. If using an existing tray application, configure its environment according to [Ollama's FAQ](https://docs.ollama.com/faq) and restart it. A new directory does not automatically migrate existing models. Do not download again if the correctly configured server already lists the model.

Record effective tag and digest from the API:

```powershell
(Invoke-RestMethod ($cfg.ollama.base_url + '/api/tags')).models |
    Where-Object { $_.name -eq $cfg.ollama.model } |
    Select-Object name,digest,size,modified_at
```

A different vision-capable model can be configured for exploratory work, but changes the experimental condition and must be validated separately. A model tag alone is mutable. Stop the project-started local server with Ctrl+C in its terminal after experiments when no longer needed.

## 7. Verify model assets

Expected layout when using the default paths:

```text
models/
├── sam3/sam3.pt
├── yoloe/
│   ├── yoloe-11s-seg.pt
│   ├── mobileclip_blt.ts
│   └── yoloe-11s-seg-pf.pt  (optional)
├── mask2former/foodseg103/mask2former/
│   ├── config.json
│   └── model.safetensors
└── siglip2/siglip2-base-patch16-224/
    ├── config.json
    ├── model.safetensors
    ├── preprocessor_config.json
    ├── special_tokens_map.json
    ├── tokenizer.json
    ├── tokenizer.model
    └── tokenizer_config.json
```

First run `& .\scripts\preflight.ps1` from the repository root with Ollama running for the full workflow. In addition, compare downloaded files to the historical reference hashes using this read-only check. It resolves external configured paths and also checks the SigLIP2 auxiliary files, which the current preflight does not check. It may take time for multi-GB files; it does not load them into memory all at once. The reference manifest is derived from the local audit, not a provider-signed manifest.

```powershell
$reference = Get-Content .\docs\MODEL_REFERENCE_SHA256.json -Raw | ConvertFrom-Json
foreach ($entry in $reference.files) {
    $p = $cfg.models.($entry.model)
    if ($entry.file) { $p = Join-Path $p $entry.file }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        Write-Host "MISSING $p"; continue
    }
    $size = (Get-Item -LiteralPath $p).Length
    $hash = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($size -eq $entry.bytes -and $hash -eq $entry.sha256) {
        Write-Host "MATCH $p"
    } else { Write-Warning "DIFFERENT FROM REFERENCE: $p ($size bytes; $hash)" }
}
```

`MATCH` verifies byte identity with the audited local reference, not permission, trustworthiness or inference accuracy. A mismatch can be a different revision or a damaged download; do not mark it as equivalent. Check provider metadata, seek the original revision if authorized, and preserve both identities for comparisons. The reference does not include the optional YOLOE PF or Ollama blob hashes. For Ollama record the digest returned by `/api/tags`. Run individual inference smoke tests and record their outputs before interpreting scientific results.
