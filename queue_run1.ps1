foreach ($m in "bm25", "dense", "hybrid") {
    Write-Host "=== validation / $m / hops=2 / rerank=True (1k sample) ==="
    & $Python run_retrieval.py --dataset hotpot --split validation --method $m --limit 1000 --hops 2 --rerank `
        --output-dir "artifacts\retrieval_${m}_rerank_hops2_1k" `
        --embedding-cache-dir artifacts\dataset_retrieval\embeddings
<<<<<<< HEAD
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed: $m rerank=True"; continue }
}
=======
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed: $m"; continue }
}
>>>>>>> f54612a2ff785ea3fdd29321fed8990f04c0e5ec
