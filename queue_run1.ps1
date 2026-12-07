param([string]$Python = "python")

foreach ($m in "bm25", "dense", "hybrid") {
    foreach ($rerank in $true, $false) {
        foreach ($h in 1, 2) {
            $rerankLabel = if ($rerank) { "True" } else { "False" }
            $rerankArgs = if ($rerank) { @("--rerank") } else { @() }

            Write-Host "=== validation / $m / hops=$h / rerank=$rerankLabel (1k sample) ==="

            & $Python run_retrieval.py `
                --dataset hotpot `
                --split validation `
                --method $m `
                --limit 1000 `
                --hops $h `
                @rerankArgs `
                --output-dir "artifacts\hotpot_validation_retrieval\retrieval_${m}_rerank${rerankLabel}_hops${h}_1k" `
                --embedding-cache-dir artifacts\dataset_retrieval\embeddings

            if ($LASTEXITCODE -ne 0) {
                Write-Error "Failed: $m rerank=$rerankLabel hops=$h"
                continue
            }
        }
    }
}
