param([string]$Root = 'G:\installations\downloads')

$ErrorActionPreference = 'Stop'
$raw = Join-Path $Root 'FashionMNIST\raw'
[System.IO.Directory]::CreateDirectory($raw) | Out-Null
$base = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion'
# Published archive MD5 and uncompressed IDX file size in bytes.
$files = [ordered]@{
    'train-images-idx3-ubyte' = @('8d4fb7e6c68d591d4c3dfef9ec88bf0d', 47040016)
    'train-labels-idx1-ubyte' = @('25c81989df183df01b3e8a0aad5dffbe', 60008)
    't10k-images-idx3-ubyte'  = @('bef4ecab320f06d8554ea6380940ec79', 7840016)
    't10k-labels-idx1-ubyte'  = @('bb300cfdad3c16e7a12a480ee83cd310', 10008)
}

foreach ($name in $files.Keys) {
    $md5, $size = $files[$name]
    $target = Join-Path $raw $name
    $archive = "$target.gz"
    if ((Test-Path -LiteralPath $archive -PathType Leaf) -and
        (Get-FileHash -LiteralPath $archive -Algorithm MD5).Hash -eq $md5) {
        Write-Host "Verified cached archive: $name.gz"
    } else {
        Write-Host "Downloading $name.gz"
        $part = "$archive.part"
        curl.exe --fail --location --retry 3 --connect-timeout 20 --output $part "$base/$name.gz"
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $name.gz" }
        if ((Get-FileHash -LiteralPath $part -Algorithm MD5).Hash -ne $md5) {
            throw "MD5 mismatch: $name.gz"
        }
        Move-Item -LiteralPath $part -Destination $archive -Force
    }

    $source = [System.IO.File]::OpenRead($archive)
    try {
        $gzip = [System.IO.Compression.GZipStream]::new(
            $source, [System.IO.Compression.CompressionMode]::Decompress)
        try {
            $output = [System.IO.File]::Create("$target.part")
            try { $gzip.CopyTo($output) } finally { $output.Dispose() }
        } finally { $gzip.Dispose() }
    } finally { $source.Dispose() }
    if ((Get-Item -LiteralPath "$target.part").Length -ne $size) {
        throw "Unexpected IDX size: $name"
    }
    Move-Item -LiteralPath "$target.part" -Destination $target -Force
}
Write-Host "Fashion-MNIST ready: $raw"
Write-Host "torchvision root: $Root"
