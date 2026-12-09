#!/usr/bin/env bash
# Minimal curl walkthrough of the main API contract against a running server.
# Usage: ./examples/curl_walkthrough.sh [BASE_URL]
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"

echo "== health =="
curl -s "$BASE/health"; echo

echo "== reset preset (seed 20261208, 6 products x 4 dims) =="
curl -s -X POST "$BASE/state/reset" -H 'Content-Type: application/json' \
  -d '{"seed":20261208,"n_products":6,"dim":4}' | python3 -m json.tool | head -40

echo "== compare: unequal shards [1,5], K=1, clip=0.05 (1e-9 two-path check) =="
curl -s -X POST "$BASE/train/compare" -H 'Content-Type: application/json' \
  -d @- <<'JSON' | python3 -m json.tool
{
  "shards": [
    [{"product_id": 0, "query": [0.2606, -0.5574, 0.0, 0.0], "label": 0}],
    [
      {"product_id": 0, "query": [0.2606, -0.5574, 0.0, 0.0], "label": 1},
      {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1},
      {"product_id": 2, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
      {"product_id": 3, "query": [0.20, 0.20, 0.30, -0.15], "label": 1},
      {"product_id": 1, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0}
    ]
  ],
  "lr": 0.1,
  "clip_threshold": 0.05,
  "max_staged_rows": 1
}
JSON

echo "== failed step (unknown product) -> rolled_back =="
curl -s -X POST "$BASE/train/step" -H 'Content-Type: application/json' \
  -d '{"shards":[[{"product_id":99,"query":[0.1,0.2,0.3,0.4],"label":0}]],"lr":0.1,"clip_threshold":1.0,"max_staged_rows":1}' \
  | python3 -m json.tool

echo "== 2e16 regression: zero 1-D vectors, K=1, expect norm 0.4 and P0=-0.25 =="
curl -s -X POST "$BASE/train/compare" -H 'Content-Type: application/json' \
  -d @- <<'JSON' | python3 -m json.tool
{
  "initial_products": [[0.0], [0.0]],
  "shards": [
    [
      {"product_id": 0, "query": [2e16], "label": 0},
      {"product_id": 1, "query": [0.0], "label": 0}
    ],
    [
      {"product_id": 0, "query": [2e16], "label": 1},
      {"product_id": 0, "query": [2.0], "label": 0},
      {"product_id": 0, "query": [2.0], "label": 0}
    ]
  ],
  "lr": 1.0,
  "clip_threshold": 0.25,
  "max_staged_rows": 1
}
JSON

echo "== field-range guard: raw shard sum beyond float32 -> compare 400, step rollback =="
curl -s -o /dev/null -w "compare HTTP %{http_code}\n" -X POST "$BASE/train/compare" \
  -H 'Content-Type: application/json' \
  -d '{"shards":[[{"product_id":0,"query":[1e39,0,0,0],"label":0}],[{"product_id":0,"query":[1e39,0,0,0],"label":1}]],"lr":1.0,"clip_threshold":0.25,"max_staged_rows":1}'
curl -s -X POST "$BASE/train/step" -H 'Content-Type: application/json' \
  -d '{"shards":[[{"product_id":0,"query":[1e39,0,0,0],"label":0}],[{"product_id":0,"query":[1e39,0,0,0],"label":1}]],"lr":1.0,"clip_threshold":0.25,"max_staged_rows":1}' \
  | python3 -m json.tool

echo "== query current step + click probability =="
curl -s -X POST "$BASE/predict" -H 'Content-Type: application/json' \
  -d '{"samples":[{"product_id":1,"query":[0.35,-0.25,0.15,0.10],"label":1}]}' | python3 -m json.tool
