-- Run on training.sample.json. Correlation IDs are local to this trace.
WITH backward AS (
  SELECT name, ts, dur, track_id
  FROM slice
  WHERE category = 'user_annotation'
    AND name IN ('metadata_hook', 'retained_hook')
),
accumulate AS (
  SELECT b.name AS backward_case, b.track_id AS caller_track, a.track_id, a.ts, a.dur
  FROM backward b
  JOIN slice a ON a.ts >= b.ts AND a.ts < b.ts + b.dur
  WHERE a.name = 'torch::autograd::AccumulateGrad'
),
copies AS (
  SELECT a.backward_case, a.caller_track, op.track_id,
         extract_arg(runtime.arg_set_id, 'args.correlation') AS cuda_correlation
  FROM accumulate a
  JOIN slice op ON op.track_id = a.track_id AND op.ts >= a.ts AND op.ts < a.ts + a.dur
  JOIN slice runtime ON runtime.track_id = op.track_id
    AND runtime.ts >= op.ts AND runtime.ts < op.ts + op.dur
    AND extract_arg(op.arg_set_id, 'args.External id') =
        extract_arg(runtime.arg_set_id, 'args.External id')
  WHERE op.name = 'aten::copy_' AND runtime.name = 'cudaMemcpyAsync'
)
SELECT c.backward_case, c.caller_track, c.track_id AS worker_track, c.cuda_correlation,
       extract_arg(gpu.arg_set_id, 'args.bytes') AS payload_bytes,
       ROUND(gpu.dur / 1000.0, 3) AS device_copy_us
FROM copies c
JOIN slice gpu ON extract_arg(gpu.arg_set_id, 'args.correlation') = c.cuda_correlation
WHERE gpu.category = 'gpu_memcpy' AND gpu.name LIKE 'Memcpy DtoD%';
