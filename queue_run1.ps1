$Python = "C:\Users\Solom\miniconda3\envs\6400_proj\python.exe"

& $Python -c "import ollama, sentence_transformers; print('imports ok')"
if ($LASTEXITCODE -ne 0) { Write-Error "Missing package."; exit 1 }

ollama list
if ($LASTEXITCODE -ne 0) { Write-Error "Ollama server not reachable."; exit 1 }

foreach ($m in "bm25", "dense", "hybrid") {
    Write-Host "=== validation / $m / rerank (1k sample) ==="
    & $Python run_retrieval.py --dataset hotpot --split validation --method $m --limit 1000 --rerank `
        --output-dir "artifacts\retrieval_${m}_rerank_1k" `
        --embedding-cache-dir artifacts\dataset_retrieval\embeddings
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed: $m"; continue }
}