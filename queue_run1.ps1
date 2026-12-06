foreach ($m in "bm25", "dense", "hybrid") {
    Write-Host "=== validation / $m / rerank (1k sample) ==="
    & $Python run_retrieval.py --dataset hotpot --split validation --method $m --limit 1000 --rerank `
        --output-dir "artifacts\retrieval_${m}_rerank_1k" `
        --embedding-cache-dir artifacts\dataset_retrieval\embeddings
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed: $m"; continue }
}
