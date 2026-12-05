param(
    [Parameter(Mandatory)][ValidateSet('Stage', 'Verify')][string]$Mode,
    [Parameter(Mandatory)][string]$InstallDir
)

$ErrorActionPreference = 'Stop'
$stage = Join-Path $PSScriptRoot 'staged'
$install = [IO.Path]::GetFullPath($InstallDir)
$ordinal = [StringComparer]::Ordinal
$ignoreCase = [StringComparer]::OrdinalIgnoreCase

try {
    if ($Mode -eq 'Verify') {
        # Inno allows a failed copy to be skipped. Check the bytes before Setup
        # can record the installed manifest, including files from older installs.
        foreach ($source in Get-ChildItem -LiteralPath $stage -File -Recurse -Force) {
            $target = Join-Path $install $source.FullName.Substring($stage.Length + 1)
            if ((Get-FileHash -LiteralPath $source.FullName).Hash -ne
                (Get-FileHash -LiteralPath $target).Hash) {
                throw "Installed file differs from the staged file: $target"
            }
        }
        exit 0
    }

    # Windows PowerShell 5.1 ships with Windows 10/11. OpenRead supports ZIP64
    # and reads from disk. ExtractToFile streams each entry as a regular file.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'components.json') -Raw |
        ConvertFrom-Json
    if ($manifest.product -cne 'RadWright Screw' -or
        $manifest.version -cnotmatch '\A[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9.-]*\z') {
        throw 'Invalid release manifest.'
    }

    # Make sure the index supplied the same archive, size and SHA-256 for every
    # layer in the manifest. Inno has already checked the downloaded bytes.
    $index = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'web-index.txt'))
    $expectedIndex = @($manifest.version)
    foreach ($layer in $manifest.layers.PSObject.Properties) {
        $value = $layer.Value
        $expectedIndex += "$($value.archive) $($value.size) $($value.sha256)"
    }
    if (($index -join "`n") -cne ($expectedIndex -join "`n") -or
        $expectedIndex.Count -ne 4 -or
        -not ($manifest.layers.cuda -and $manifest.layers.runtime -and $manifest.layers.app)) {
        throw 'The download index does not match the release manifest.'
    }

    New-Item -Path $stage -ItemType Directory | Out-Null
    $allFiles = [Collections.Generic.HashSet[string]]::new($ignoreCase)
    $checkedPaths = [Collections.Generic.HashSet[string]]::new($ignoreCase)
    foreach ($property in $manifest.layers.PSObject.Properties) {
        $layer = $property.Value
        $remaining = [Collections.Generic.HashSet[string]]::new($ordinal)
        foreach ($name in $layer.files) {
            if (-not $remaining.Add($name)) {
                throw "Duplicate file in the release manifest: $name"
            }
        }
        $archive = Join-Path $PSScriptRoot ([IO.Path]::GetFileName($layer.archive))
        if ((Get-Item -LiteralPath $archive).Length -ne $layer.size) {
            throw "The downloaded archive has the wrong size: $archive"
        }
        $zip = [IO.Compression.ZipFile]::OpenRead($archive)
        try {
            $unpacked = 0L
            foreach ($entry in $zip.Entries) {
                $rel = $entry.FullName
                $unpacked += $entry.Length
                if ($unpacked -gt $layer.size -or -not $remaining.Remove($rel) -or
                    -not $allFiles.Add($rel) -or $rel -ieq 'components.json') {
                    throw "Unexpected entry or size in the release archive: $rel"
                }

                # Match app_update._safe_rel and reject Windows aliases,
                # including device names and trailing dots or spaces.
                foreach ($part in $rel.Split('/')) {
                    if ($part -notmatch '\A[A-Za-z0-9 ._+()@-]+\z' -or
                        $part -match '[. ]\z' -or
                        $part -match '\A(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]) *(\.|\z)') {
                        throw "Unsafe archive path: $rel"
                    }
                }
                $relativePath = $rel.Replace('/', [IO.Path]::DirectorySeparatorChar)
                $target = [IO.Path]::GetFullPath((Join-Path $stage $relativePath))
                if (-not $target.StartsWith($stage + '\', [StringComparison]::OrdinalIgnoreCase)) {
                    throw "Unsafe archive path: $rel"
                }

                # Refuse to copy through an existing junction or symlink.
                $existing = Join-Path $install $relativePath
                while ($existing -and $checkedPaths.Add($existing)) {
                    $item = Get-Item -LiteralPath $existing -Force -ErrorAction SilentlyContinue
                    if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                        throw "The install path contains a reparse point: $existing"
                    }
                    $existing = [IO.Path]::GetDirectoryName($existing)
                }

                [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target)
            }
            if ($remaining.Count -ne 0) {
                throw "The archive is missing files named in the release manifest: $archive"
            }
        } finally {
            $zip.Dispose()
        }
        Remove-Item -LiteralPath $archive
    }
    if (-not $allFiles.Contains('PedicleScrewSimulator.exe')) {
        throw 'The release is missing PedicleScrewSimulator.exe.'
    }
} catch {
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'layer-error.txt') -Encoding Default
    exit 1
}
